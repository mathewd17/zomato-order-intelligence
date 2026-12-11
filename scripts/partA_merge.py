import pandas as pd

# Load datasets
train = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")

# Merge train dataset with restaurant 
train_merged = train.merge(
    restaurants,
    how="left",
    on="restaurant_id",
    indicator="_merge_restaurant"
)

print("Merged shape:", train_merged.shape)
print("\nRestaurant merge results:")
print(train_merged["_merge_restaurant"].value_counts())


# Merge train dataset with customer 

customers = pd.read_csv("data/customers.csv")

train_merged = train_merged.merge(
    customers,
    how="left",
    on="customer_id",
    indicator="_merge_customer",
    suffixes=("", "_customer")
)

print("\nMerged shape after customer join:", train_merged.shape)
print("\nCustomer merge results:")
print(train_merged["_merge_customer"].value_counts())


# Verify merge results
assert len(train_merged) == len(train)
assert train_merged["_merge_restaurant"].eq("both").all()
assert train_merged["_merge_customer"].eq("both").all()

# Verify city columns
print("\nCity columns:")
print(train_merged[["city", "city_customer"]].head())

# Drop customer city
train_merged = train_merged.drop(columns=["city_customer"])

print("\nFinal merged shape:", train_merged.shape)
print("\nMerge validation passed!")



# City-wise and weather-wise analysis
city_weather_summary = (
    train_merged
    .groupby(["city", "weather"])
    .agg(
        avg_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean")
    )
    .reset_index()
)

city_weather_summary["avg_delivery_time"] = (
    city_weather_summary["avg_delivery_time"].round(2)
)

city_weather_summary["cancellation_rate"] = (
    city_weather_summary["cancellation_rate"] * 100
).round(2)

print("\nCity and weather summary:")
print(city_weather_summary.to_string(index=False))


# Percentage of deliveries exceeding 60 minutes
train_merged["is_late_delivery"] = (
    train_merged["delivery_time_min"] > 60
).astype(int)

city_late_summary = (
    train_merged
    .groupby("city")
    .agg(
        total_orders=("order_id", "count"),
        late_orders=("is_late_delivery", "sum"),
        late_delivery_percentage=("is_late_delivery", "mean")
    )
    .reset_index()
)

city_late_summary["late_delivery_percentage"] = (
    city_late_summary["late_delivery_percentage"] * 100
).round(2)

print("\nCity-wise late delivery summary:")
print(city_late_summary.to_string(index=False))



# NumPy implementation
import numpy as np

delivery_time = train_merged["delivery_time_min"].to_numpy()
cities = train_merged["city"].to_numpy()
weather = train_merged["weather"].to_numpy()

late_mask = delivery_time > 60
city_mask = cities == "Bengaluru"

late_percentage = (
    np.sum(late_mask & city_mask) /
    np.sum(city_mask)
) * 100

print("Bengaluru late delivery percentage:", late_percentage.round(2), "%")


unique_cities = np.unique(cities)

for city in unique_cities:
    city_mask = cities == city

    late_percentage = (
        np.sum(late_mask & city_mask) /
        np.sum(city_mask)
    ) * 100

    print(f"{city}: {late_percentage:.2f}%")


unique_weather = np.unique(weather)

print("\nCities:", unique_cities)
print("Weather conditions:", unique_weather)


# Calculate average delivery time by city and weather
eta_matrix = np.zeros((len(unique_cities), len(unique_weather)))

for i, city in enumerate(unique_cities):
    for j, condition in enumerate(unique_weather):

        mask = (cities == city) & (weather == condition)

        eta_matrix[i, j] = np.mean(delivery_time[mask])

print("\nNumPy average delivery time matrix:")
print(eta_matrix.round(2))



# Generate an exact Pandas matrix for comparison
pandas_eta_matrix = (
    train_merged
    .pivot_table(
        index="city",
        columns="weather",
        values="delivery_time_min",
        aggfunc="mean"
    )
    .reindex(index=unique_cities, columns=unique_weather)
    .to_numpy()
)

# Compare Pandas and NumPy results
assert np.allclose(
    eta_matrix,
    pandas_eta_matrix,
    atol=1e-6
)

print("\nPandas and NumPy ETA matrices match!")



# Skewness analysis
for column in ["delivery_time_min", "order_value_inr"]:

    original_skew = train_merged[column].skew()

    log_skew = np.log1p(train_merged[column]).skew()

    print(f"\n{column}")
    print(f"Skewness before log: {original_skew:.4f}")
    print(f"Skewness after log: {log_skew:.4f}")


# Correlation analysis
correlation = (
    train_merged
    .select_dtypes(include="number")
    .corr()["delivery_time_min"]
    .drop(["delivery_time_min", "is_late_delivery"])
)

top_3_correlations = correlation.abs().nlargest(3).index

print("\nTop 3 correlations with delivery time:")

for column in top_3_correlations:
    print(f"{column}: {correlation[column]:.4f}")




# Hypothesis Tests

from scipy.stats import shapiro, mannwhitneyu, kruskal, chi2_contingency

# Hypothesis Test 1: Weather vs Delivery Time

clear_group = train_merged.loc[
    train_merged["weather"] == "clear",
    "delivery_time_min"
]

rain_group = train_merged.loc[
    train_merged["weather"] == "rain",
    "delivery_time_min"
]

clear_sample = clear_group.sample(n=500, random_state=42)
rain_sample = rain_group.sample(n=500, random_state=42)

clear_stat, clear_p = shapiro(clear_sample)
rain_stat, rain_p = shapiro(rain_sample)

print("\nShapiro-Wilk Normality Test")
print(f"Clear weather p-value: {clear_p:.6f}")
print(f"Rain weather p-value: {rain_p:.6f}")

alpha = 0.05

if clear_p < alpha:
    print("Clear group: Not normally distributed")
else:
    print("Clear group: No significant evidence against normality")

if rain_p < alpha:
    print("Rain group: Not normally distributed")
else:
    print("Rain group: No significant evidence against normality")


# Mann-Whitney U test
u_stat, p_value = mannwhitneyu(
    clear_group,
    rain_group,
    alternative="two-sided"
)

print("\nMann-Whitney U Test")
print(f"U statistic: {u_stat:.2f}")
print(f"P-value: {p_value:.6f}")

if p_value < 0.05:
    print("Reject H0: Delivery-time distributions differ between clear and rain.")
else:
    print("Fail to reject H0: Insufficient evidence of a difference.")


# Hypothesis Test 2: City vs Delivery Time

cities = train_merged["city"].unique()

print("\nShapiro-Wilk Normality Test by City")

for city in cities:
    city_data = train_merged.loc[
        train_merged["city"] == city,
        "delivery_time_min"
    ]

    sample = city_data.sample(n=500, random_state=42)

    statistic, p_value = shapiro(sample)

    print(f"{city}: p-value = {p_value:.6f}")


city_groups = [
    train_merged.loc[
        train_merged["city"] == city,
        "delivery_time_min"
    ]
    for city in cities
]

statistic, p_value = kruskal(*city_groups)

print("\nKruskal-Wallis Test")
print(f"H statistic: {statistic:.2f}")
print(f"P-value: {p_value:.6f}")

if p_value < 0.05:
    print("Reject H0: At least one city has a different delivery-time distribution.")
else:
    print("Fail to reject H0: Insufficient evidence of a difference.")


# Hypothesis Test 3: Payment Mode vs Cancellation

# Create observed frequency table
observed = pd.crosstab(
    train_merged["payment_mode"],
    train_merged["cancelled"]
)

# Perform Chi-square test
chi2_stat, p_value, degrees_of_freedom, expected = (
    chi2_contingency(observed)
)

# Display results
print("\nObserved Frequencies")
print(observed)

print("\nExpected Frequencies")
print(
    pd.DataFrame(
        expected,
        index=observed.index,
        columns=observed.columns
    )
)

print("\nChi-square Test of Independence")
print(f"Chi-square statistic: {chi2_stat:.4f}")
print(f"Degrees of freedom: {degrees_of_freedom}")
print(f"P-value: {p_value:.6f}")

if p_value < 0.05:
    print("Reject H0: Payment mode and cancellation are associated.")
else:
    print("Fail to reject H0: Insufficient evidence of an association.")


# Hypothesis Test 4: Confidence Interval for Mean Delivery Time

import math

mean_eta = train_merged["delivery_time_min"].mean()
std_eta = train_merged["delivery_time_min"].std()
n = len(train_merged)

margin_error = 1.96 * (std_eta / math.sqrt(n))

lower_limit = mean_eta - margin_error
upper_limit = mean_eta + margin_error

print("\n95% Confidence Interval for Mean Delivery Time")
print(f"Mean: {mean_eta:.2f}")
print(f"Lower limit: {lower_limit:.2f}")
print(f"Upper limit: {upper_limit:.2f}")