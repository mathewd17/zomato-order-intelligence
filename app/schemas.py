from typing import Literal
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    restaurant_id: int
    order_ts: str
    city: str
    items: int = Field(ge=1)
    order_value_inr: float
    distance_km: float
    prep_time_min: float
    rider_load: float
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str
    promo_used: Literal[0, 1]
    is_value_outlier: Literal[0, 1]


class SupportRequest(BaseModel):
    question: str = Field(min_length=1)