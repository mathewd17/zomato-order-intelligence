import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features, create_preprocessor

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