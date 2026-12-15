import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

from src.features import build_features, create_preprocessor

from sklearn.metrics import root_mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import GridSearchCV

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

from sklearn.model_selection import RandomizedSearchCV
from sklearn.base import clone
import hashlib
import json
from pathlib import Path

import joblib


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

# Create a fixed validation split for ETA regression
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size= 0.20,
    random_state= 42
)
print("\nSub-training shape:", X_subtrain.shape)
print("Validation shape:", X_val.shape)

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



# Evaluate training performance
train_rmse = root_mean_squared_error(y_train, eta_pipeline.predict(X_train))

print("\nLinear Regression Training RMSE:", round(train_rmse, 2))


# Get feature names after preprocessing
feature_names = eta_pipeline.named_steps["preprocessing"].get_feature_names_out()

# Get Linear Regression coefficients
coefficients = eta_pipeline.named_steps["model"].coef_

# Create a DataFrame
coef_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

# Sort by absolute coefficient value
coef_df["Absolute Coefficient"] = coef_df["Coefficient"].abs()

top_3 = coef_df.sort_values(
    by="Absolute Coefficient",
    ascending=False
).head(3)

print("\nTop 3 Linear Regression Coefficients:")
print(top_3[["Feature", "Coefficient"]].to_string(index=False))


# KNN Regression: 5-fold cross-validation

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

k_values = range(3, 32, 2)

knn_results = []

print()

for k in k_values:

    knn_pipeline = Pipeline([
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
            create_preprocessor(linear_model=False)
            ),
        (
            "model", 
            KNeighborsRegressor(n_neighbors=k)
            )
    ])

    scores = cross_val_score(
        knn_pipeline,
        X_train,
        y_train,
        cv=kf,
        scoring="neg_root_mean_squared_error"
    )

    mean_rmse = -scores.mean()

    knn_results.append((k, mean_rmse))

    print(f"k = {k}, Mean CV RMSE = {mean_rmse:.3f}")


# Ridge, Lasso and ElasticNet

# Test 8 alpha values
alpha_values = np.logspace(-3, 3, 8)

def tune_model(model, model_name):

    model_pipeline = Pipeline([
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
            "model", model
        )
    ])

    grid_search = GridSearchCV(
        estimator= model_pipeline,
        param_grid= {"model__alpha": alpha_values},
        scoring= "neg_root_mean_squared_error",
        cv= kf,
        n_jobs= -1
    )

    grid_search.fit(X_train, y_train)

    print(f"\n{model_name}")
    print(f"Best alpha: {round(grid_search.best_params_["model__alpha"], 5)}")
    print(f"Best Mean CV RMSE: {round(-grid_search.best_score_, 4)}")

    return grid_search

# Tune all 3 models

ridge_search = tune_model(
    Ridge(), "Ridge Regression"
)

lasso_search = tune_model(
    Lasso(max_iter=10000), "Lasso Regression"
)

elasticnet_search = tune_model(
    ElasticNet(max_iter=10000, l1_ratio=0.5),
    "ElasticNet Regression"
)

# Check which model lasso removed

lasso_model = lasso_search.best_estimator_.named_steps["model"]

feature_names = (
    lasso_search.best_estimator_.named_steps["preprocessing"].get_feature_names_out()
)

zero_features = [
    feature_names[i]
    for i, coefficient in enumerate(lasso_model.coef_)
    if coefficient == 0
]

print("\nLasso Features in Zero Coefficients:")
print(zero_features)
print("Total features removed:", len(zero_features))



# Random Forest Regression

rf_pipeline = Pipeline([
    (
        "feature_engineering",
        FunctionTransformer(
            build_features,
            kw_args= {"freq_counts": freq_counts},
            validate= False
        )
    ),
    (
        "preprocessing",
        create_preprocessor(linear_model= False)
    ),
    (
        "model",
        RandomForestRegressor(
            n_estimators= 200,
            oob_score= True,
            random_state= 42,
            n_jobs= -1
        )
    )
])

# Train using sub-training data
rf_pipeline.fit(X_subtrain, y_subtrain)

# Predict validation data
rf_val_predictions = rf_pipeline.predict(X_val)

# Evaluate Random Forest
rf_val_r2 = r2_score(y_val, rf_val_predictions)

# Get OOB R2 score
rf_oob_r2 = rf_pipeline.named_steps["model"].oob_score_

print("\nRandom Forest Results")
print(f"OOB R2: {round(rf_oob_r2, 4)}")
print(f"Validation R2: {round(rf_val_r2, 4)}")


# Feature importance: Random Forest
rf_model = rf_pipeline.named_steps["model"]

# Get transformed validation features
rf_feature_engineering = rf_pipeline.named_steps["feature_engineering"]
rf_preprocessor = rf_pipeline.named_steps["preprocessing"]

X_val_features = rf_feature_engineering.transform(X_val)
X_val_preprocessed = rf_preprocessor.transform(X_val_features)

feature_names = rf_preprocessor.get_feature_names_out()

# 1. Impurity-based importance
impurity_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})
impurity_importance = impurity_importance.sort_values(
    by= "Importance",
    ascending= False
)

print("\nTop 5 Features - Impurity Importance:")
print(impurity_importance.head(5).to_string(index= False))

# 2. Permutation importance
permutation_result = permutation_importance(
    rf_model,
    X_val_preprocessed,
    y_val,
    scoring="r2",
    n_repeats=10,
    random_state= 42,
    n_jobs= -1
)

permutation_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": permutation_result.importances_mean
})

permutation_df = permutation_df.sort_values(
    by= "Importance",
    ascending= False
)

print("\nTop 5 Features - Permutation Importance:")
print(permutation_df.head(5).to_string(index=False))


# XGBoost Regression

# Prepare features using the same training/validation split
xgb_preprocessing = Pipeline([
    (
        "feature_engineering",
        FunctionTransformer(
            build_features,
            kw_args= {"freq_counts": freq_counts},
            validate= False
        )
    ),
    (
        "preprocessing",
        create_preprocessor(linear_model= False)
    )
])

X_subtrain_processed = xgb_preprocessing.fit_transform(X_subtrain, y_subtrain)
X_val_processed = xgb_preprocessing.transform(X_val)

# Create XGBoost model
xgb_model = XGBRegressor(
    n_estimators= 1000,
    learning_rate= 0.05,
    max_depth= 6,
    subsample= 0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=50,
    random_state=42,
    n_jobs=-1
)

# Train with early stopping
xgb_model.fit(
    X_subtrain_processed,
    y_subtrain,
    eval_set= [(X_val_preprocessed, y_val)],
    verbose= False
)
# Evaluate validation performance
xgb_val_predictions = xgb_model.predict(X_val_processed)

xgb_val_r2 = r2_score(y_val, xgb_val_predictions)
xgb_val_rmse = root_mean_squared_error(y_val, xgb_val_predictions)

print("\nXGBoost Results")
print("Best Iteration:", xgb_model.best_iteration)
print("Validation R2:", round(xgb_val_r2, 4))
print("Validation RMSE:", round(xgb_val_rmse, 4))


rf_val_rmse = root_mean_squared_error(y_val, rf_val_predictions)
print("\nRandom Forest Validation RMSE:", round(rf_val_rmse, 4))



# Random Forest Grid Search

rf_search_pipeline = Pipeline([
    (
        "feature_engineering",
        FunctionTransformer(
            build_features,
            kw_args= {"freq_counts": freq_counts},
            validate= False
        )
    ),
    (
        "preprocessing",
        create_preprocessor(linear_model= False)
    ),
    (
        "model",
        RandomForestRegressor(
            random_state= 42,
            n_jobs= -1
        )
    )
])

rf_param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 15, 25],
    "model__min_samples_leaf": [1, 5]
}
rf_grid_search = GridSearchCV(
    estimator= rf_search_pipeline,
    param_grid= rf_param_grid,
    scoring= "neg_root_mean_squared_error",
    cv= kf,
    n_jobs= -1,
    refit= False
)

rf_grid_search.fit(X_subtrain, y_subtrain)

print("\nRandom Forest Grid Search")
print("Best Parameters:", rf_grid_search.best_params_)
print("Best Mean CV RMSE:", round(-rf_grid_search.best_score_, 4))
print("Configurations Tested:", len(rf_grid_search.cv_results_["params"]))



# Evaluate all Grid Search configurations on validation data

rf_grid_results = []

for i, params in enumerate(rf_grid_search.cv_results_["params"]):

    candidate = clone(rf_search_pipeline)
    candidate.set_params(**params)

    candidate.fit(X_subtrain, y_subtrain)

    predictions = candidate.predict(X_val)

    val_rmse = root_mean_squared_error(y_val, predictions)

    cv_rmse = -rf_grid_search.cv_results_["mean_test_score"][i]
    cv_std = rf_grid_search.cv_results_["std_test_score"][i]

    rf_grid_results.append({
        "params": params,
        "cv_rmse_mean": cv_rmse,
        "cv_rmse_std": cv_std,
        "val_rmse": val_rmse
    })

print("\nGrid Search Validation Results")

for result in rf_grid_results:
    print(
        "CV RMSE:", round(result["cv_rmse_mean"], 4),
        "| Validation RMSE:", round(result["val_rmse"], 4),
        "| Parameters:", result["params"]
    )


# XGBoost Random Search

xgb_search_pipeline = Pipeline([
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
        create_preprocessor(linear_model=False)
    ),
    (
        "model", 
        XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=42,
            n_jobs=1
        )
    )
])

xgb_param_distributions = {
    "model__n_estimators": [100, 200, 300, 500, 700],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "model__min_child_weight": [1, 3, 5, 7]
}

# Run XGBoost Random Search

xgb_random_search = RandomizedSearchCV(
    estimator=xgb_search_pipeline,
    param_distributions=xgb_param_distributions,
    n_iter=20,
    scoring="neg_root_mean_squared_error",
    cv=kf,
    random_state=42,
    n_jobs=-1,
    refit=False,
    verbose=1
)

xgb_random_search.fit(X_subtrain, y_subtrain)

print("\nXGBoost Random Search")
print("Best Parameters:", xgb_random_search.best_params_)
print("Best Mean CV RMSE:", round(-xgb_random_search.best_score_, 4))
print("Configurations Tested:", len(xgb_random_search.cv_results_["params"]))


# Evaluate XGBoost Random Search configurations on validation data

xgb_random_results = []

for i, params in enumerate(xgb_random_search.cv_results_["params"]):

    candidate = clone(xgb_search_pipeline)
    candidate.set_params(**params)

    candidate.fit(X_subtrain, y_subtrain)

    predictions = candidate.predict(X_val)

    val_rmse = root_mean_squared_error(y_val, predictions)

    cv_rmse = -xgb_random_search.cv_results_["mean_test_score"][i]
    cv_std = xgb_random_search.cv_results_["std_test_score"][i]

    xgb_random_results.append({
        "params": params,
        "cv_rmse_mean": cv_rmse,
        "cv_rmse_std": cv_std,
        "val_rmse": val_rmse
    })

print("\nXGBoost Random Search Validation Results")

for result in xgb_random_results:
    print(
        "CV RMSE:", round(result["cv_rmse_mean"], 4),
        "| Validation RMSE:", round(result["val_rmse"], 4),
        "| Parameters:", result["params"]
    )


# Create Experiment Log

# Generate SHA-256 hash of training data
data_hash = hashlib.sha256(
    Path("data/train.csv").read_bytes()
).hexdigest()

experiment_rows = []

# Add Random Forest experiments
for i, result in enumerate(rf_grid_results, start=1):
    experiment_rows.append({
        "run_id": f"RF_GRID_{i:02d}",
        "model": "Random Forest",
        "data_version": data_hash,
        "params_json": json.dumps(result["params"], sort_keys=True),
        "cv_rmse_mean": result["cv_rmse_mean"],
        "cv_rmse_std": result["cv_rmse_std"],
        "val_rmse": result["val_rmse"],
        "test_rmse": None,
        "test_mae": None,
        "test_r2": None,
        "notes": "Grid Search"
    })

# Add XGBoost experiments
for i, result in enumerate(xgb_random_results, start=1):
    experiment_rows.append({
        "run_id": f"XGB_RANDOM_{i:02d}",
        "model": "XGBoost",
        "data_version": data_hash,
        "params_json": json.dumps(result["params"], sort_keys=True),
        "cv_rmse_mean": result["cv_rmse_mean"],
        "cv_rmse_std": result["cv_rmse_std"],
        "val_rmse": result["val_rmse"],
        "test_rmse": None,
        "test_mae": None,
        "test_r2": None,
        "notes": "Random Search"
    })

experiment_log = pd.DataFrame(experiment_rows)

experiment_log.to_csv(
    "experiments/experiment_log.csv",
    index=False
)

print("\nExperiment Log Created")
print("Total experiments:", len(experiment_log))
print("Unique data hashes:", experiment_log["data_version"].nunique())



# Final Model Evaluation

# Select the best XGBoost configuration
final_eta_model = clone(xgb_search_pipeline)

final_eta_model.set_params(
    **xgb_random_search.best_params_
)

# Train on the complete training dataset
final_eta_model.fit(X_train, y_train)

# Predict on the untouched test dataset
test_predictions = final_eta_model.predict(X_test)

# Calculate residuals: actual - predicted
residuals = y_test - test_predictions

print("\nFinal XGBoost Test Evaluation")
print("Test RMSE:", round(root_mean_squared_error(y_test, test_predictions), 4))

print("Residual Mean:", round(residuals.mean(), 4))
print("Residual Std:", round(residuals.std(), 4))



# Segment-wise Error Analysis

# Create evaluation dataframe
evaluation_df = X_test[["city", "distance_km"]].copy()

evaluation_df["actual"] = y_test
evaluation_df["predicted"] = test_predictions
evaluation_df["residual"] = residuals

# Helper function for calculating metrics
def calculate_metrics(group):
    return pd.Series({
        "count": len(group),
        "RMSE": root_mean_squared_error(
            group["actual"], group["predicted"]
        ),
        "Residual Std": group["residual"].std()
    })


# 1. City-wise RMSE
city_results = evaluation_df.groupby("city").apply(
    calculate_metrics,
    include_groups=False
)

print("\nCity-wise Error Analysis")
print(city_results.round(4))


# 2. Distance bands
evaluation_df["distance_band"] = pd.cut(
    evaluation_df["distance_km"],
    bins=[0, 2, 5, np.inf],
    labels=["short", "medium", "long"],
    include_lowest=True
)

# Calculate metrics for orders with known distance
distance_results = evaluation_df.dropna(
    subset=["distance_band"]
    ).groupby(
        "distance_band", observed=False
    ).apply(
        calculate_metrics,
        include_groups=False
)

print("\nDistance-wise Error Analysis")
print(distance_results.round(4))


# 3. Missing distance orders
missing_distance_results = calculate_metrics(
    evaluation_df[evaluation_df["distance_km"].isna()]
)

print("\nDistance Missing")
print(missing_distance_results.round(4))



# Save and verify final ETA pipeline

# Ensure models directory exists
Path("models").mkdir(exist_ok=True)

# Save the complete fitted pipeline
model_path = Path("models/eta_pipeline.joblib")

joblib.dump(final_eta_model, model_path, compress= 3)

# Check file size
file_size_mb = model_path.stat().st_size / (1024 * 1024)

# Calculate SHA-256 hash
model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()

print("\nFinal ETA Model Artefact")
print(f"File size: {round(file_size_mb, 2)}MB")
print(f"SHA-256: {model_hash}")

# Reload the saved pipeline
loaded_model = joblib.load(model_path)

# Test prediction on five test orders
sample_predictions = loaded_model.predict(X_test.head(5))

print("\nFive predictions from reloaded model:")
print(sample_predictions)

assert file_size_mb < 25, "Model exceeds 25 MB!"
print("Model size check passed!")



# Add FINAL row to experiment log

best_xgb_result = next(
    result for result in xgb_random_results if result["params"] == xgb_random_search.best_params_
)

test_rmse = root_mean_squared_error(y_test, test_predictions)
test_mae = mean_absolute_error(y_test, test_predictions)
test_r2 = r2_score(y_test, test_predictions)

experiment_log.loc[len(experiment_log)] = {
    "run_id": "FINAL",
    "model": "XGBoost",
    "data_version": data_hash,
    "params_json": json.dumps(
        xgb_random_search.best_params_, sort_keys=True
    ),
    "cv_rmse_mean": best_xgb_result["cv_rmse_mean"],
    "cv_rmse_std": best_xgb_result["cv_rmse_std"],
    "val_rmse": best_xgb_result["val_rmse"],
    "test_rmse": test_rmse,
    "test_mae": test_mae,
    "test_r2": test_r2,
    "notes": "Final selected model, fitted on full training data"
}

experiment_log.to_csv(
    "experiments/experiment_log.csv",
    index=False
)

print("\nFinal Experiment Log Verification")
print("Total rows:", len(experiment_log))
print("FINAL rows:", (experiment_log["run_id"] == "FINAL").sum())
print("Test RMSE:", round(test_rmse, 4))
print("Test MAE:", round(test_mae, 4))
print("Test R2:", round(test_r2, 4))