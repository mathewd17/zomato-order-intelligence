import pandas as pd

from src.features import build_features

# Load training data
train = pd.read_csv("data/train.csv")

# Calculate restaurant frequencies using training data
freq_counts = train["restaurant_id"].value_counts().to_dict()

# Generate features
featured_df = build_features(train, freq_counts)

# Display results
print("Original training shape:", train.shape)
print("Feature-engineered shape:", featured_df.shape)

print("\nNew feature columns:")
print(
    featured_df[
        [
            "hour",
            "peak_hour",
            "hour_sin",
            "hour_cos",
            "restaurant_frequency",
            "distance_rain_interaction",
            "distance_band"
        ]
    ].head()
)

print("\nMissing restaurant information:")
print(featured_df["avg_prep_min"].isna().sum())

print("\nDistance band counts:")
print(featured_df["distance_band"].value_counts(dropna=False))

print("\nAll feature-engineered columns:")
print(featured_df.columns.tolist())

print("\nColumn data types:")
print(featured_df.dtypes)
