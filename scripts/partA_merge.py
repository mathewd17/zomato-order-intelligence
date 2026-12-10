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


