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