import pandas as pd
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders, flag_outliers, impute_train_test

# load raw dataset
raw_df = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

# clean dataset
cleaned_df = clean_orders(raw_df)


# split dataset into train and test sets
train_df, test_df = train_test_split(
    cleaned_df, test_size=0.2, 
    random_state=42, 
    stratify=cleaned_df["cancelled"]
    )

# Display split information
print("\nTraining shape:", train_df.shape)
print("Testing shape:", test_df.shape)

print("\nCancellation distribution:")
print("Original:")
print(cleaned_df["cancelled"].value_counts(normalize=True))

print("\nTraining:")
print(train_df["cancelled"].value_counts(normalize=True))

print("\nTesting:")
print(test_df["cancelled"].value_counts(normalize=True))

# Flag outliers in both training and testing datasets
train_df, test_df = flag_outliers(train_df, test_df)


assert len(train_df) == 9568
assert len(test_df) == 2392

assert "is_value_outlier" in train_df.columns
assert "is_value_outlier" in test_df.columns

assert train_df["is_value_outlier"].isin([0, 1]).all()
assert test_df["is_value_outlier"].isin([0, 1]).all()

print("Outlier flagging checks passed!")


print("\nFinal Training shape:", train_df.shape)
print("Final Testing shape:", test_df.shape)


# Save datasets after outlier flagging
train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print("\nTrain and test datasets saved successfully!")


print("\nMissing values in training:")
print(train_df.isnull().sum())

print("\nMissing values in testing:")
print(test_df.isnull().sum())
print("")

# Impute missing values in both training and testing datasets
train_imputed, test_imputed = impute_train_test(train_df, test_df)

columns_to_check = ["distance_km", "prep_time_min", "rider_load", "weather"]

assert train_imputed[columns_to_check].isnull().sum().sum() == 0
assert test_imputed[columns_to_check].isnull().sum().sum() == 0

print("\nMissing value imputation checks passed!")

train_imputed.to_csv("data/train_imputed.csv", index=False)
test_imputed.to_csv("data/test_imputed.csv", index=False)

print("Imputed datasets saved successfully!\n")


