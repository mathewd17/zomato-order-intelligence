import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def build_features(df, freq_counts):

    df = df.copy()

    # join restaurant info
    restaurant = pd.read_csv("data/restaurants.csv")

    df = df.merge(restaurant, how="left", on="restaurant_id")

    # extract hour and identify peak hours
    df["order_ts"] = pd.to_datetime(df["order_ts"])

    df["hour"] = df["order_ts"].dt.hour

    df["peak_hour"] = df["hour"].between(19, 21).astype(int)

    # cyclical encoding of hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # frequency encoding of restaurant_id
    df["restaurant_frequency"] = df["restaurant_id"].map(freq_counts).fillna(0)

    # Interaction feature: distance multiplied by rain indicator
    rain_indicator = df["weather"].str.contains("rain", case=False, na=False).astype(int)

    df["distance_rain_interaction"] = df["distance_km"] * rain_indicator

    # 6. Binned feature: distance categories
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[0, 2, 5, np.inf],
        labels=["short", "medium", "long"],
        include_lowest=True
    )

    return df



def create_preprocessor(linear_model=True):

    numeric_features = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "is_value_outlier",
        "rating",
        "avg_prep_min",
        "price_tier",
        "hour",
        "peak_hour",
        "hour_sin",
        "hour_cos",
        "restaurant_frequency",
        "distance_rain_interaction"
    ]

    categorical_features = [
        "city",
        "weather",
        "payment_mode",
        "cuisine",
        "distance_band"
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first" if linear_model else None,
            handle_unknown="ignore"
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor
