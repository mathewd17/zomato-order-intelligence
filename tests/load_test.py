import httpx
import pandas as pd

# Load 100 records with complete API inputs
df = pd.read_csv("data/test.csv")

required_columns = [
    "restaurant_id", "order_ts", "city", "items",
    "order_value_inr", "distance_km", "prep_time_min",
    "rider_load", "weather", "payment_mode",
    "promo_used", "is_value_outlier"
]

df = df.dropna(subset=required_columns).head(100)

assert len(df) == 100, f"Expected 100 records, found {len(df)}"

# Send ETA and cancellation requests
with httpx.Client(
    base_url="http://127.0.0.1:8000",
    timeout=60.0
) as client:
    for _, row in df.iterrows():
        payload = {
            "restaurant_id": int(row["restaurant_id"]),
            "order_ts": str(row["order_ts"]),
            "city": str(row["city"]),
            "items": int(row["items"]),
            "order_value_inr": float(row["order_value_inr"]),
            "distance_km": float(row["distance_km"]),
            "prep_time_min": float(row["prep_time_min"]),
            "rider_load": float(row["rider_load"]),
            "weather": str(row["weather"]),
            "payment_mode": str(row["payment_mode"]),
            "promo_used": int(row["promo_used"]),
            "is_value_outlier": int(row["is_value_outlier"])
        }

        eta = client.post("/predict/eta", json=payload)
        cancel = client.post("/predict/cancel-risk", json=payload)

        assert eta.status_code == 200, eta.text
        assert cancel.status_code == 200, cancel.text

        print(f"Completed record {len(df[df.index <= row.name])}/100")

# Retrieve monitoring metrics
print("Successfully sent 200 prediction requests.")
print(httpx.get("http://127.0.0.1:8000/monitoring").json())