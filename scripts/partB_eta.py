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
    print(f"Best alpha: {grid_search.best_params_["model__alpha"]}")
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