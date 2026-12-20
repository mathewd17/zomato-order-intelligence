import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Load reference and comparison datasets
train_df = pd.read_csv(ROOT / "data" / "train.csv")
test_df = pd.read_csv(ROOT / "data" / "test.csv")

# Define the features to monitor
numeric_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used"
]

categorical_features = ["weather"]

# Calculate numerical drift using KS test and PSI
def calculate_numeric_drift(reference, actual):
    reference = reference.dropna()
    actual = actual.dropna()

    # KS two-sample test
    ks_stat, ks_pvalue = ks_2samp(reference, actual)

    # Create 10 reference quantile bins, removing duplicate edges
    quantile_edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, 11))
    )

    bins = np.concatenate(([-np.inf], quantile_edges[1:-1], [np.inf]))

    reference_bins = pd.cut(reference, bins=bins, include_lowest=True)
    actual_bins = pd.cut(actual, bins=bins, include_lowest=True)

    reference_share = reference_bins.value_counts(normalize=True, sort=False)
    actual_share = actual_bins.value_counts(normalize=True, sort=False)

    # Add a small value only to empty bins
    reference_share = reference_share + (reference_share == 0) * 0.0001
    actual_share = actual_share + (actual_share == 0) * 0.0001

    reference_share = reference_share / reference_share.sum()
    actual_share = actual_share / actual_share.sum()

    # Calculate PSI
    psi = np.sum(
        (actual_share - reference_share)
        * np.log(actual_share / reference_share)
    )

    return {
        "ks_statistic": ks_stat,
        "ks_pvalue": ks_pvalue,
        "psi": psi,
        "actual_bins": len(bins) - 1
    }


# Calculate categorical PSI, treating missing values as a category
def calculate_categorical_psi(reference, actual, categories):
    reference = reference.fillna("missing").astype(str)
    actual = actual.fillna("missing").astype(str)

    reference_share = (
        reference.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    actual_share = (
        actual.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    # Add a small value only to empty bins
    reference_share = reference_share + (reference_share == 0) * 0.0001
    actual_share = actual_share + (actual_share == 0) * 0.0001

    reference_share = reference_share / reference_share.sum()
    actual_share = actual_share / actual_share.sum()

    psi = np.sum(
        (actual_share - reference_share)
        * np.log(actual_share / reference_share)
    )

    return psi


# Compare training and test distributions
results = []

for feature in numeric_features:
    metrics = calculate_numeric_drift(
        train_df[feature],
        test_df[feature]
    )

    results.append({
        "feature": feature,
        **metrics
    })

numeric_results = pd.DataFrame(results)

weather_psi = calculate_categorical_psi(
    train_df["weather"],
    test_df["weather"],
    ["clear", "rain", "heavy_rain", "missing"]
)

print("\nNumerical drift results:")
print(numeric_results.to_string(index=False))

print("\nWeather PSI:", round(weather_psi, 4))


# Create an artificially shifted test dataset
shifted_df = test_df.copy()

# Increase delivery distance by 4 km
shifted_df["distance_km"] = shifted_df["distance_km"] + 4

# Change weather categories until heavy_rain reaches 25%
rng = np.random.default_rng(42)

target_count = round(len(shifted_df) * 0.25)
current_count = (shifted_df["weather"] == "heavy_rain").sum()
required_changes = target_count - current_count

eligible_indices = shifted_df.index[
    shifted_df["weather"] != "heavy_rain"
]

selected_indices = rng.choice(
    eligible_indices,
    size=required_changes,
    replace=False
)

shifted_df.loc[selected_indices, "weather"] = "heavy_rain"

print("\nShifted dataset:")
print("Heavy rain count:", (shifted_df["weather"] == "heavy_rain").sum())
print("Heavy rain share:", round(
    (shifted_df["weather"] == "heavy_rain").sum() / len(shifted_df), 4
))



# Calculate numerical drift for shifted data
shifted_results = []

for feature in numeric_features:
    metrics = calculate_numeric_drift(
        train_df[feature],
        shifted_df[feature]
    )

    shifted_results.append({
        "feature": feature,
        **metrics
    })

shifted_numeric_results = pd.DataFrame(shifted_results)

# Calculate shifted weather PSI
shifted_weather_psi = calculate_categorical_psi(
    train_df["weather"],
    shifted_df["weather"],
    ["clear", "rain", "heavy_rain", "missing"]
)

print("\nShifted numerical drift results:")
print(shifted_numeric_results.to_string(index=False))

print("\nShifted weather PSI:", round(shifted_weather_psi, 4))


# Consolidate normal and shifted drift results
normal_comparison = numeric_results[
    ["feature", "ks_statistic", "ks_pvalue", "psi", "actual_bins"]
].rename(columns={
    "ks_statistic": "normal_ks",
    "ks_pvalue": "normal_pvalue",
    "psi": "normal_psi",
    "actual_bins": "normal_bins"
})

shifted_comparison = shifted_numeric_results[
    ["feature", "ks_statistic", "ks_pvalue", "psi", "actual_bins"]
].rename(columns={
    "ks_statistic": "shifted_ks",
    "ks_pvalue": "shifted_pvalue",
    "psi": "shifted_psi",
    "actual_bins": "shifted_bins"
})

comparison = normal_comparison.merge(
    shifted_comparison,
    on="feature"
)

print("\nNormal vs Shifted Drift Comparison:")
print(comparison.to_string(index=False))

print("\nWeather PSI Comparison:")
print(f"Normal weather PSI: {weather_psi:.4f}")
print(f"Shifted weather PSI: {shifted_weather_psi:.4f}")