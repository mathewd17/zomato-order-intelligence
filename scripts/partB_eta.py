import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

from src.features import build_features, create_preprocessor

# loading original training and testing datasets
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

#calculate the mean delivery time from the training dataset only
baseline_mean = train["delivery_time_min"].mean()

# Predict the same mean for every test order
baseline_predictions = np.full(len(test), baseline_mean)

# calculate the RMSE for the baseline model
baseline_rmse = np.sqrt(
    mean_squared_error(test["delivery_time_min"], baseline_predictions)
)

# Calculate the target RMSE for a 30% reduction
target_rmse = baseline_rmse * 0.7

print("Baseline Mean:", round(baseline_mean, 2))
print("Baseline Test RMSE:", round(baseline_rmse, 2))
print("Target RMSE (30% reduction):", round(target_rmse, 2))



# Separate features and target
excluded_columns = [
    "delivery_time_min",
    "cancelled",
    "refund_issued"
]

X_train = train.drop(columns=excluded_columns)
y_train = train["delivery_time_min"]

X_test = test.drop(columns=excluded_columns)
y_test = test["delivery_time_min"]


# Calculate restaurant frequencies using training data only
freq_counts = X_train["restaurant_id"].value_counts().to_dict()


# Create the complete ETA pipeline
eta_pipeline = Pipeline([
    (
        "feature_engineering",
        FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )
    ),
    (
        "preprocessing",
        create_preprocessor(linear_model=True)
    ),
    (
        "model",
        LinearRegression()
    )
])


# Train the pipeline
eta_pipeline.fit(X_train, y_train)

# Generate predictions
train_predictions = eta_pipeline.predict(X_train)
test_predictions = eta_pipeline.predict(X_test)

print("\nPipeline training completed!")
print("Training predictions:", train_predictions[:5])
print("Test predictions:", test_predictions[:5])


# Get the fitted preprocessing step
preprocessor = eta_pipeline.named_steps["preprocessing"]

# Transform training data
X_matrix = preprocessor.transform(
    eta_pipeline.named_steps["feature_engineering"].transform(X_train)
)

# Convert sparse matrix to dense if required
if hasattr(X_matrix, "toarray"):
    X_matrix = X_matrix.toarray()

# Add intercept column
X_with_intercept = np.column_stack([
    np.ones(len(X_matrix)),
    X_matrix
])

# Calculate matrix rank
rank = np.linalg.matrix_rank(X_with_intercept)

print("\nDesign Matrix Shape:", X_matrix.shape)
print("Matrix Rank:", rank)
print("Total Columns Including Intercept:", X_matrix.shape[1] + 1)


