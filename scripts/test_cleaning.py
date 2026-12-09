import pandas as pd
from src.cleaning import clean_orders

df = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

cleaned_df = clean_orders(df)

print("\nFinal shape:", cleaned_df.shape)

print("\nCity values after cleaning:")
print(cleaned_df["city"].value_counts())

print("\nWeather values after cleaning:")
print(cleaned_df["weather"].value_counts(dropna=False))



# Acceptance checks

expected_cities = {
    "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"
}

assert not cleaned_df.duplicated().any()
assert set(cleaned_df["city"].unique()) == expected_cities
assert (cleaned_df["items"] >= 1).all()
assert (cleaned_df["distance_km"].dropna() > 0).all()
assert cleaned_df["order_ts"].between(
    "2026-01-01 00:00",
    "2026-04-30 23:59"
).all()
assert pd.api.types.is_numeric_dtype(cleaned_df["order_value_inr"])

print("\nAll acceptance checks passed!\n")