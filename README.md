# Zomato Order Intelligence Platform

## Project Overview

An end-to-end AI/ML platform for food delivery
order intelligence.

The platform covers:
- Delivery Time Prediction
- Cancellation Risk Prediction
- Customer Segmentation
- Anomaly Detection
- Restaurant Recommendation
- LLM-powered Support Assistant
- Model Serving and Monitoring

## Dataset Description

The project uses synthetic data generated using
`data/generate_data.py` (seed: 2026).

### Data Dictionary

#### orders.csv (Raw Dataset)

| Column | Description |
|---|---|
| order_id | Unique order identifier |
| customer_id | Customer identifier; joins with customers.csv |
| restaurant_id | Restaurant identifier; joins with restaurants.csv |
| order_ts | Order timestamp; stored in two date formats |
| city | Customer city; contains inconsistent casing, spaces and Bangalore spelling |
| items | Number of items in the order |
| order_value_inr | Order value in INR; some values stored as formatted text |
| distance_km | Distance between restaurant and customer |
| prep_time_min | Kitchen preparation time |
| rider_load | Number of orders already assigned to the rider |
| weather | Weather condition: clear, rain, heavy_rain or missing |
| payment_mode | Payment method |
| promo_used | Whether a promotional offer was used (0/1) |
| delivery_time_min | Actual delivery time in minutes; ETA regression target |
| cancelled | Whether the order was cancelled (0/1); classification target |
| refund_issued | Whether a refund was issued (0/1); recorded after the order outcome |

#### Other Files

| File | Description |
|---|---|
| restaurants.csv | Restaurant information including cuisine, rating, average preparation time and price tier. |
| customers.csv | Customer information including monthly orders, average order value, promotional usage and late-night ordering behaviour. |
| anomaly_truth.csv | Contains order IDs of 120 artificially injected anomalous orders. Used exclusively for evaluating anomaly detection. |
| interactions.csv | User-restaurant ratings used for building the restaurant recommender. Its user_id is separate from customers.csv customer_id. |
| tickets.csv | 600 synthetic customer support tickets with six predefined categories. |
| help_center.json | Contains 18 synthetic policy documents used by the RAG support assistant. |
| golden_set.json | Contains 16 questions with their expected policy document IDs for evaluating retrieval performance. |

## Technology Stack

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- PyTorch
- Hugging Face Transformers
- FastAPI
- Docker

## Project Status

Currently under development.