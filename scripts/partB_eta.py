import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

from src.features import build_features, create_preprocessor

from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import GridSearchCV

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor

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