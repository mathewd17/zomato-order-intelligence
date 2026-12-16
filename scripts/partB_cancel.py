import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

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