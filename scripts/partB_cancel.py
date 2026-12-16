import pandas as pd
import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features, create_preprocessor
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, average_precision_score

from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

from sklearn.tree import DecisionTreeClassifier, export_text
import json
from pathlib import Path

import shap
import joblib

# load training and test dataset
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

TARGET = "cancelled"

# Class distribution
print("Training class distribution:")
print(train[TARGET].value_counts())

print("\nTest class distribution:")
print(test[TARGET].value_counts())


# Never-cancelled classifier
dummy = DummyClassifier(strategy="most_frequent")

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

X_test = test.drop(columns=[TARGET])
y_test = test[TARGET]

dummy.fit(X_train, y_train)
dummy_predictions = dummy.predict(X_test)

dummpy_accuracy = accuracy_score(y_test, dummy_predictions)

# No-skill PR-AUC equals the positive class rate
no_skill_pr_auc = y_test.mean()

print(f"\nDummy classifier accuracy: {round(dummpy_accuracy, 4)}")
print(f"No-skill PR-AUC: {round(no_skill_pr_auc, 4)}")



freq_counts = X_train["restaurant_id"].value_counts().to_dict()

# Deliberately leaky feature set
leaky_features = [
    col for col in X_train.columns if col not in [TARGET]
]

X_train_leaky = X_train[leaky_features]
X_test_leaky = X_test[leaky_features]

# Preprocessing and model pipeline
leaky_pipeline = Pipeline([
    (
        "feature_engineering",
        FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate= False
        )
    ),
    (
        "preprocessing",
        create_preprocessor(linear_model= True)
    ),
    (
        "model",
        LogisticRegression(max_iter= 1000)
    )
])

# Train and evaluate

leaky_pipeline.fit(X_train_leaky, y_train)

leaky_probabilities = leaky_pipeline.predict_proba(X_test_leaky)[:,1]

leaky_roc_auc = roc_auc_score(y_test, leaky_probabilities)

print(f"\nLeaky Logistic Regression ROC-AUC: {round(leaky_roc_auc, 4)}")


# Remove leakage features
leakage_columns = ["refund_issued", "delivery_time_min"]

X_train_clean = X_train.drop(columns=leakage_columns)
X_test_clean = X_test.drop(columns=leakage_columns)

print("Leakage columns removed:")
print(leakage_columns)

print("Training features:", X_train_clean.shape)
print("Test features:", X_test_clean.shape)


# Default Logistic Regression pipeline
default_pipeline = Pipeline([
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
        LogisticRegression(max_iter=1000)
    )
])

# Train
default_pipeline.fit(X_train_clean, y_train)

# Predict
default_predictions = default_pipeline.predict(X_test_clean)
default_probabilities = default_pipeline.predict_proba(X_test_clean)[:, 1]

# Confusion matrix
cm = confusion_matrix(y_test, default_predictions)

# Metrics
precision = precision_score(y_test, default_predictions)
recall = recall_score(y_test, default_predictions)
f1 = f1_score(y_test, default_predictions)

print("\nDefault Logistic Regression")
print(f"Confusion Matrix:\n {cm}")
print(f"Precision: {round(precision, 4)}")
print(f"Recall: {round(recall, 4)}")
print(f"F1-score: {round(f1, 4)}")

# Compare predictions and probabilities
comparison = pd.DataFrame({
    "Actual": y_test.iloc[:5].values,
    "Predicted Class": default_predictions[:5],
    "Cancellation Probability": default_probabilities[:5]
})

print("\nFirst 5 Test Predictions:")
print(comparison)


tn, fp, fn, tp = cm.ravel()

# Manual calculations for default model
manual_precision = tp / (tp + fp)
manual_recall = tp / (tp + fn)

manual_f1 = (
    2 * manual_precision * manual_recall
    / (manual_precision + manual_recall)
)

print("\nManual Metric Verification")
print("Precision:", round(manual_precision, 4))
print("Recall:", round(manual_recall, 4))
print("F1:", round(manual_f1, 4))

assert abs(manual_precision - precision) < 1e-10
assert abs(manual_recall - recall) < 1e-10
assert abs(manual_f1 - f1) < 1e-10

print("All manual calculations match sklearn!")



# Class-weighted Logistic Regression pipeline
balanced_pipeline = Pipeline([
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
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
])

# Train
balanced_pipeline.fit(X_train_clean, y_train)

# Predict classes and probabilities
balanced_predictions = balanced_pipeline.predict(X_test_clean)
balanced_probabilities = balanced_pipeline.predict_proba(X_test_clean)[:, 1]

# Confusion matrix
balanced_cm = confusion_matrix(y_test, balanced_predictions)

# Calculate metrics
balanced_precision = precision_score(y_test, balanced_predictions)
balanced_recall = recall_score(y_test, balanced_predictions)
balanced_f1 = f1_score(y_test, balanced_predictions)

# Display results
print("\nClass-weighted Logistic Regression")
print(f"Confusion Matrix:\n {balanced_cm}")
print(f"Precision: {round(balanced_precision, 4)}")
print(f"Recall: {round(balanced_recall, 4)}")
print(f"F1-score: {round(balanced_f1, 4)}")

# First five predictions
balanced_comparison = pd.DataFrame({
    "Actual": y_test.iloc[:5].values,
    "Predicted Class": balanced_predictions[:5],
    "Cancellation Probability": balanced_probabilities[:5]
})

print("\nFirst 5 Test Predictions:")
print(balanced_comparison)


# Manual calculations for balanced model
balanced_tn, balanced_fp, balanced_fn, balanced_tp = balanced_cm.ravel()

balanced_manual_precision = balanced_tp / (balanced_tp + balanced_fp)
balanced_manual_recall = balanced_tp / (balanced_tp + balanced_fn)

balanced_manual_f1 = (
    2 * balanced_manual_precision * balanced_manual_recall
    / (balanced_manual_precision + balanced_manual_recall)
)

print("\nBalanced Model — Manual Verification")
print(f"Precision: {round(balanced_manual_precision, 4)}")
print(f"Recall: {round(balanced_manual_recall, 4)}")
print(f"F1: {round(balanced_manual_f1, 4)}")

assert abs(balanced_manual_precision - balanced_precision) < 1e-10
assert abs(balanced_manual_recall - balanced_recall) < 1e-10
assert abs(balanced_manual_f1 - balanced_f1) < 1e-10

print("All manual calculations match sklearn!")



# creating stratified fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

cv_splits = list(cv.split(X_train_clean, y_train))

# Default Logistic Regression
lr_default = LogisticRegression(max_iter= 1000)

# Class-weighted Logistic Regression
lr_balanced = LogisticRegression(
    max_iter= 1000,
    class_weight= "balanced"
)

# Logistic Regression with SMOTE
lr_smote = ImbPipeline([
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
        create_preprocessor(linear_model= True)
    ),
    (
        "smote",
        SMOTE(random_state= 42)
    ),
    (
        "model",
        LogisticRegression(max_iter= 1000)
    ) 
])

# Random Forest with class weights
rf_balanced = RandomForestClassifier(
    n_estimators= 200,
    class_weight= "balanced",
    random_state= 42,
    n_jobs= -1
)

# XGBoost with class weights
scale_pos_weight = (y_train == 0).sum() / (y_train ==1).sum()

xgb_balanced = XGBClassifier(
    n_estimators= 200,
    max_depth= 4,
    learning_rate=0.05,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

# reusable pipeline function

def create_model_pipeline(model):
    return Pipeline([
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
        ("model", model)
    ])

pipeline_default = create_model_pipeline(lr_default)

pipeline_balanced = create_model_pipeline(lr_balanced)

pipeline_rf = create_model_pipeline(rf_balanced)

pipeline_xgb = create_model_pipeline(xgb_balanced)


# Cross Validation

models = {
    "Logistic Regression": pipeline_default,
    "Balanced Logistic Regression": pipeline_balanced,
    "Logistic Regression + SMOTE": lr_smote,
    "Random Forest": pipeline_rf,
    "XGBoost": pipeline_xgb
}

scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc"
}

results = []

for model_name, pipeline in models.items():

    scores = cross_validate(
        pipeline,
        X_train_clean,
        y_train,
        cv=cv_splits,
        scoring=scoring,
        n_jobs=-1
    )
    results.append({
        "Model": model_name,
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1": scores["test_f1"].mean(),
        "PR-AUC": scores["test_pr_auc"].mean(),
        "PR-AUC Std": scores["test_pr_auc"].std(),
        "ROC-AUC": scores["test_roc_auc"].mean()
    })

results_df = pd.DataFrame(results)
print("\nMean cross-validation table")
print(results_df.round(4).to_string(index=False))



# Decision Tree - Unpruned

tree_pipeline = Pipeline([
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
        DecisionTreeClassifier(
            criterion="gini",
            random_state=42
        )
    )
])

# Training and evaluation

tree_pipeline.fit(X_train_clean, y_train)

tree_train_prob = tree_pipeline.predict_proba(X_train_clean)[:, 1]
tree_test_prob = tree_pipeline.predict_proba(X_test_clean)[:, 1]

tree_train_pr_auc = average_precision_score(
    y_train, tree_train_prob
)

tree_test_pr_auc = average_precision_score(
    y_test, tree_test_prob
)

print("\nUnpruned Decision Tree")
print(f"Training PR-AUC: {round(tree_train_pr_auc, 4)}")
print(f"Test PR-AUC: {round(tree_test_pr_auc, 4)}")


# Decision Tree - Pruned

pruned_tree_pipeline = Pipeline([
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
        DecisionTreeClassifier(
            criterion="gini",
            max_depth=5,
            min_samples_leaf=50,
            random_state=42
        )
    )
])

# Training and evaluation

pruned_tree_pipeline.fit(X_train_clean, y_train)

pruned_train_prob = pruned_tree_pipeline.predict_proba(X_train_clean)[:, 1]
pruned_test_prob = pruned_tree_pipeline.predict_proba(X_test_clean)[:, 1]

pruned_train_pr_auc = average_precision_score(
    y_train, pruned_train_prob
)

pruned_test_pr_auc = average_precision_score(
    y_test, pruned_test_prob
)

print("\nPruned Decision Tree")
print(f"Training PR-AUC: {round(pruned_train_pr_auc, 4)}")
print(f"Test PR-AUC: {round(pruned_test_pr_auc, 4)}")

# Manual root Gini calculation
total = len(y_train)

p0 = (y_train == 0).sum() / total
p1 = (y_train == 1).sum() / total

manual_gini = 1 - (p0**2 + p1**2)

# Get Gini from the fitted pruned tree
library_gini = (
    pruned_tree_pipeline
    .named_steps["model"]
    .tree_
    .impurity[0]
)

print(f"\nManual Root Gini: {manual_gini}")
print(f"Library Root Gini: {library_gini}")

assert abs(manual_gini - library_gini) < 1e-9

print("Root Gini verification passed!")


# Extract decision rules from the pruned tree
tree_rules = export_text(
    pruned_tree_pipeline.named_steps["model"],
    feature_names=(
        pruned_tree_pipeline
        .named_steps["preprocessing"]
        .get_feature_names_out().tolist()
    ),
    max_depth=4
)

print("\nPruned Decision Tree Rules:")
print(tree_rules)

# Generate class predictions using the default threshold (0.5)
tree_predictions = pruned_tree_pipeline.predict(X_test_clean)

print("Predicted class counts:")
print(pd.Series(tree_predictions).value_counts())

# how strongly the model estimates cancellation risk
print("\nPredicted probability range:")
print("Minimum:", pruned_test_prob.min())
print("Maximum:", pruned_test_prob.max())


# Generate out-of-fold cancellation probabilities
oof_probabilities = cross_val_predict(
    pipeline_default,
    X_train_clean,
    y_train,
    cv=cv_splits,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

# Check the number of generated probabilities
print(f"\nNumber of OOF predictions: {len(oof_probabilities)}")

# Display the first five cancellation probabilities
print(f"First five OOF probabilities: {oof_probabilities[:5]}")


# Define the business costs
FN_COST = 120  # Cost of missing an actual cancellation (INR)
FP_COST = 15   # Cost of incorrectly flagging a successful order (INR)

# Generate thresholds from 0.05 to 0.95 in increments of 0.01
thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

cost_results = []

# Evaluate each threshold
for threshold in thresholds:

    # Convert predicted probabilities into class predictions
    # Probability >= threshold means the order is flagged
    oof_predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    # Calculate false negatives and false positives
    tn, fp, fn, tp = confusion_matrix(
        y_train,
        oof_predictions
    ).ravel()

    # Calculate total business cost
    total_cost = (FN_COST * fn) + (FP_COST * fp)

    # cost per 1000 orders
    cost_per_1000 = (total_cost / len(y_train)) * 1000

    cost_results.append({
        "Threshold": threshold,
        "False Negatives": fn,
        "False Positives": fp,
        "Cost per 1000 Orders": cost_per_1000
    })

# Convert results into a DataFrame
cost_df = pd.DataFrame(cost_results)

# Identify the threshold with the lowest business cost
best_row = cost_df.loc[
    cost_df["Cost per 1000 Orders"].idxmin()
]

print("\nOptimal Threshold Results:")
print(best_row.round(2).to_string())

print("\nFive Lowest-Cost Thresholds:")
print(cost_df.nsmallest(5, "Cost per 1000 Orders").round(2).to_string(index=False))


# Fit on the complete training dataset
pipeline_default.fit(X_train_clean, y_train)

test_probabilities = pipeline_default.predict_proba(X_test_clean)[:, 1]

best_threshold = float(best_row["Threshold"])
print(f"\nSelected threshold: {best_threshold}")

# Compare the optimal threshold with the default threshold
for threshold in [best_threshold, 0.5]:

    test_predictions = (test_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        test_predictions
    ).ravel()

    precision = precision_score(y_test, test_predictions)
    recall = recall_score(y_test, test_predictions)

    # Calculate business cost
    total_cost = (120 * fn) + (15 * fp)

    # cost per 1,000 orders
    cost_per_1000 = (total_cost / len(y_test)) * 1000

    print(f"\nThreshold: {threshold}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, test_predictions))
    print(f"Precision: {round(precision, 4)}")
    print(f"Recall: {round(recall, 4)}")
    print(f"Cost per 1000 orders: {round(cost_per_1000, 2)}")


# Create the models directory if it doesn't already exist
models_dir = Path("models")
models_dir.mkdir(parents=True, exist_ok=True)

# Define the threshold configuration
threshold_data = {
    "model": "Logistic Regression",
    "threshold": best_threshold,
    "false_negative_cost_inr": 120,
    "false_positive_cost_inr": 15
}

# Save the threshold configuration as JSON
threshold_path = models_dir / "cancel_threshold.json"

with open(threshold_path, "w") as file:
    json.dump(threshold_data, file, indent=4)

print("\nThreshold saved successfully!")




# Fit XGBoost on the complete training dataset for SHAP analysis
pipeline_xgb.fit(X_train_clean, y_train)

print("\nXGBoost pipeline fitted successfully!")

# Extract the transformed test features, excluding the final model step
X_test_transformed = pipeline_xgb[:-1].transform(X_test_clean)

# Convert sparse matrix to a dense array if necessary
if hasattr(X_test_transformed, "toarray"):
    X_test_transformed = X_test_transformed.toarray()

# Get the names of the transformed features
feature_names = (
    pipeline_xgb.named_steps["preprocessing"].get_feature_names_out()
)

# Extract the fitted XGBoost model
xgb_model = pipeline_xgb.named_steps["model"]

print("Transformed test data shape:", X_test_transformed.shape)
print("Number of feature names:", len(feature_names))
print("XGBoost model extracted successfully!")

# Create a TreeExplainer for the fitted XGBoost model
explainer = shap.TreeExplainer(xgb_model)

# Calculate SHAP values for the test dataset
shap_values = explainer.shap_values(X_test_transformed)

print("SHAP values shape:", shap_values.shape)
print("Base value:", explainer.expected_value)


# Calculate the average absolute SHAP contribution for each feature
mean_abs_shap = np.abs(shap_values).mean(axis=0)

# Create a table of feature importance
shap_importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean Absolute SHAP": mean_abs_shap
})

# Sort features from most important to least important
shap_importance = shap_importance.sort_values(
    by="Mean Absolute SHAP",
    ascending=False
)

# Display the top 5 features
print("\nTop 5 Features by SHAP Importance:")
print(shap_importance.head(5).to_string(index=False))


# Get cancellation probabilities from the fitted XGBoost pipeline
test_probabilities = pipeline_xgb.predict_proba(X_test_clean)[:, 1]

# Find the indices of the highest, median and lowest risk orders
highest_risk_idx = np.argmax(test_probabilities)
median_risk_idx = np.argsort(test_probabilities)[len(test_probabilities) // 2]
lowest_risk_idx = np.argmin(test_probabilities)

# Store the selected orders and their risk probabilities
selected_orders = {
    "Highest Risk": highest_risk_idx,
    "Median Risk": median_risk_idx,
    "Lowest Risk": lowest_risk_idx
}

# Display the selected orders
for label, idx in selected_orders.items():
    print(
        f"{label}: Index={idx}, "
        f"Cancellation Probability={test_probabilities[idx]:.4f}"
    )


# Explain the three selected orders
for label, idx in selected_orders.items():

    print(f"\n{'=' * 50}")
    print(label)
    print(f"{'=' * 50}")

    # Get SHAP contributions for this order
    order_shap = shap_values[idx]

    # Get the three features with the largest absolute contributions
    top_indices = np.argsort(np.abs(order_shap))[-3:][::-1]

    print(f"Cancellation Probability: {test_probabilities[idx]:.4f}")
    print(f"Base Value: {explainer.expected_value:.6f}")

    for feature_idx in top_indices:
        print(
            f"{feature_names[feature_idx]}: "
            f"{order_shap[feature_idx]:+.6f}"
        )


# Get XGBoost predictions in raw log-odds (margin) space
raw_predictions = xgb_model.predict(
    X_test_transformed,
    output_margin=True
)

# Verify SHAP additivity for the three selected orders
for label, idx in selected_orders.items():

    # Reconstruct the raw prediction using base value and SHAP contributions
    reconstructed_prediction = (
        explainer.expected_value + shap_values[idx].sum()
    )

    # Get the actual raw prediction from XGBoost
    actual_prediction = raw_predictions[idx]

    # Calculate the difference
    difference = abs(
        reconstructed_prediction - actual_prediction
    )

    print(f"\n{label}")
    print(f"Reconstructed: {reconstructed_prediction:.8f}")
    print(f"Actual:        {actual_prediction:.8f}")
    print(f"Difference:    {difference:.10f}")

    # Confirm that the difference is within the required tolerance
    assert difference < 1e-4, "SHAP additivity check failed!"

print("\nAll SHAP additivity checks passed!")


# Create the models directory if it doesn't exist
models_dir = Path("models")
models_dir.mkdir(parents=True, exist_ok=True)

# Define the pipeline save path
pipeline_path = models_dir / "cancel_pipeline.joblib"

# Save the final fitted Logistic Regression pipeline
joblib.dump(pipeline_default, pipeline_path, compress=3)

# Check the saved file size
file_size_mb = pipeline_path.stat().st_size / (1024 * 1024)

print(f"Pipeline saved: {pipeline_path}")
print(f"File size: {file_size_mb:.2f} MB")

# Verify that feature engineering is the first pipeline step
print(f"Pipeline steps: {list(pipeline_default.named_steps.keys())}")

assert file_size_mb < 25, "Pipeline exceeds the 25 MB limit!"
assert list(pipeline_default.named_steps.keys())[0] == "feature_engineering"

print("Task 16 pipeline verification passed!")

