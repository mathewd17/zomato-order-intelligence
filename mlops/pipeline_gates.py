import sys
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_squared_error, average_precision_score


# Project paths
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


TRAIN_PATH = Path(
    sys.argv[1] if len(sys.argv) > 1
    else ROOT / "data" / "train.csv"
)
TEST_PATH = ROOT / "data" / "test.csv"

ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"


# Load datasets and saved pipelines
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

eta_model = joblib.load(ETA_MODEL_PATH)
cancel_model = joblib.load(CANCEL_MODEL_PATH)

DROP_COLUMNS = [
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "order_id",
    "customer_id"
]

X_train = train_df.drop(columns=DROP_COLUMNS)
X_test = test_df.drop(columns=DROP_COLUMNS)

y_eta_train = train_df["delivery_time_min"]
y_eta_test = test_df["delivery_time_min"]

y_cancel_train = train_df["cancelled"]
y_cancel_test = test_df["cancelled"]


# Data-quality gate
def data_quality_gate():

    reasons = []

    expected_features = {
        "eta": 37,
        "cancellation": 32
    }

    pipelines = {
        "eta": eta_model,
        "cancellation": cancel_model
    }

    for name, pipeline in pipelines.items():

        try:
            transformed = pipeline.named_steps[
                "feature_engineering"
            ].transform(X_train)

            transformed = pipeline.named_steps[
                "preprocessing"
            ].transform(transformed)

            transformed = np.asarray(transformed)

            if np.isnan(transformed).any():
                reasons.append(
                    f"{name}: missing values remain after preprocessing"
                )

            if transformed.shape[1] != expected_features[name]:
                reasons.append(
                    f"{name}: expected {expected_features[name]} features, "
                    f"found {transformed.shape[1]}"
                )

            constant_count = sum(
                np.unique(transformed[:, i]).size <= 1
                for i in range(transformed.shape[1])
            )

            if constant_count > 0:
                reasons.append(
                    f"{name}: {constant_count} constant features found"
                )

        except Exception as error:
            reasons.append(f"{name}: preprocessing failed - {error}")

    # Check raw training data for constant numeric columns
    constant_columns = [
        column
        for column in train_df.select_dtypes(include=np.number).columns
        if train_df[column].nunique(dropna=False) <= 1
    ]

    if constant_columns:
        reasons.append(
            f"Constant columns found in training data: {constant_columns}"
        )
    
    if not y_cancel_train.isin([0, 1]).all():
        reasons.append("Cancellation target contains values other than 0 and 1")

    minority_share = y_cancel_train.value_counts(normalize=True).min()

    if minority_share < 0.05:
        reasons.append(
            f"Minority class share is {minority_share:.4f}, below 5%"
        )

    return len(reasons) == 0, reasons


# Model-performance gate
def model_gate():

    reasons = []

    eta_predictions = eta_model.predict(X_test)

    eta_rmse = np.sqrt(
        mean_squared_error(y_eta_test, eta_predictions)
    )

    baseline_prediction = y_eta_train.mean()

    baseline_predictions = np.full(
        len(y_eta_test),
        baseline_prediction
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_eta_test, baseline_predictions)
    )

    eta_limit = baseline_rmse * 0.70

    if eta_rmse > eta_limit:
        reasons.append(
            f"ETA RMSE {eta_rmse:.4f} is not at least 30% "
            f"below baseline RMSE {baseline_rmse:.4f}"
        )

    cancel_probabilities = cancel_model.predict_proba(X_test)[:, 1]

    cancel_pr_auc = average_precision_score(
        y_cancel_test,
        cancel_probabilities
    )

    positive_rate = y_cancel_test.mean()

    if cancel_pr_auc < 2 * positive_rate:
        reasons.append(
            f"Cancellation PR-AUC {cancel_pr_auc:.4f} is less than "
            f"twice the positive rate {positive_rate:.4f}"
        )

    if np.isnan(cancel_probabilities).any():
        reasons.append("Cancellation predictions contain NaN values")

    print("\nModel metrics:")
    print(f"ETA baseline RMSE: {baseline_rmse:.4f}")
    print(f"ETA model RMSE: {eta_rmse:.4f}")
    print(f"Cancellation PR-AUC: {cancel_pr_auc:.4f}")
    print(f"Cancellation positive rate: {positive_rate:.4f}")

    return len(reasons) == 0, reasons


# Prediction-output gate
def output_gate():

    reasons = []

    eta_predictions = eta_model.predict(X_test)

    cancel_predictions = cancel_model.predict(X_test)

    if not np.all(eta_predictions > 0):
        reasons.append("ETA predictions contain zero or negative values")

    if not np.isin(cancel_predictions, [0, 1]).all():
        reasons.append("Cancellation predictions contain invalid labels")

    return len(reasons) == 0, reasons


# Run all release gates
def run_gates():

    gates = {
        "Data-quality gate": data_quality_gate,
        "Model-performance gate": model_gate,
        "Output gate": output_gate
    }

    overall_pass = True

    print("Zomato Order Intelligence — Release Gates")
    print("=" * 50)

    for name, gate_function in gates.items():

        passed, reasons = gate_function()

        print(f"\n{name}: {'PASS' if passed else 'FAIL'}")

        if reasons:
            for reason in reasons:
                print(f"  - {reason}")

        if not passed:
            overall_pass = False

    print("\n" + "=" * 50)

    print(
        "RELEASE STATUS:",
        "PASS" if overall_pass else "FAIL"
    )

    return overall_pass


if __name__ == "__main__":

    success = run_gates()

    if not success:
        sys.exit(1)

