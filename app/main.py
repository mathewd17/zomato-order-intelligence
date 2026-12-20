import json
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI
from contextlib import asynccontextmanager

from app.schemas import PredictionRequest, SupportRequest

from scripts import partD_retrieval
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize_output

from mlops import monitoring
import time

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

ETA_MODEL_PATH = PROJECT_ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = PROJECT_ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "cancel_threshold.json"


# Load all required models once when the application starts
@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.eta_model = joblib.load(ETA_MODEL_PATH)
    app.state.cancel_model = joblib.load(CANCEL_MODEL_PATH)

    with open(THRESHOLD_PATH, "r") as file:
        config = json.load(file)

    app.state.cancel_threshold = config["threshold"]

    # Part D: Load retrieval models and shared language model
    partD_retrieval.load_retrieval_models()
    partD_retrieval.load_llm()


    yield


# Initialize the API
app = FastAPI(
    title="Zomato Order Intelligence API",
    lifespan=lifespan
)


# Convert request data into a DataFrame
def prepare_input(request):
    return pd.DataFrame([request.model_dump()])


# Welcome endpoint
@app.get("/")
def home():
    return {"message": "Welcome to Zomato Order Intelligence API"}


# Health check endpoint
@app.get("/health")
def health():
    return {"status": "ok"}


# API information
@app.get("/info")
def info():
    return {
        "eta_model": "ETA Regression Pipeline",
        "cancel_model": "Logistic Regression",
        "support_model": "Qwen2.5-0.5B-Instruct",
        "model_version": "1.0",
        "eta_features": [
            "items", "order_value_inr", "distance_km",
            "prep_time_min", "rider_load", "promo_used",
            "is_value_outlier", "rating", "avg_prep_min",
            "price_tier", "hour", "peak_hour", "hour_sin",
            "hour_cos", "restaurant_frequency",
            "distance_rain_interaction", "city", "weather",
            "payment_mode", "cuisine", "distance_band"
        ]
    }

# Expose monitoring metrics
@app.get("/monitoring")
def monitoring_metrics():
    return monitoring.get_metrics()



# ETA prediction with structured logging and latency monitoring
@app.post("/predict/eta")
def predict_eta(request: PredictionRequest):

    start_time = time.perf_counter()

    try:
        input_df = prepare_input(request)

        prediction = app.state.eta_model.predict(input_df)[0]
        eta_minutes = round(float(prediction), 2)

        latency_ms = (time.perf_counter() - start_time) * 1000

        monitoring.log_prediction(
            endpoint="/predict/eta",
            prediction=eta_minutes,
            confidence=None,
            latency_ms=latency_ms,
            model_version="1.0"
        )

        return {
            "eta_minutes": eta_minutes,
            "model_version": "1.0"
        }

    except Exception:
        monitoring.record_error()
        raise

# Cancellation prediction with structured logging and monitoring
@app.post("/predict/cancel-risk")
def predict_cancel_risk(request: PredictionRequest):

    start_time = time.perf_counter()

    try:
        input_df = prepare_input(request)

        probability = float(
            app.state.cancel_model.predict_proba(input_df)[0][1]
        )

        threshold = app.state.cancel_threshold
        flag = int(probability >= threshold)

        latency_ms = (time.perf_counter() - start_time) * 1000

        monitoring.log_prediction(
            endpoint="/predict/cancel-risk",
            prediction=flag,
            confidence=round(probability, 4),
            latency_ms=latency_ms,
            model_version="1.0"
        )

        monitoring.record_cancel_flag(flag)

        return {
            "cancel_probability": round(probability, 4),
            "flag": flag,
            "threshold": threshold,
            "model_version": "1.0"
        }

    except Exception:
        monitoring.record_error()
        raise


# Support assistant
@app.post("/support/ask")
def support_ask(request: SupportRequest):

    question = request.question

    # Input guard: Check for prompt injection
    input_decision = check_input(question)

    if input_decision["blocked"]:
        return {
            "answer": "I cannot process this request. Please contact support.",
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": input_decision,
                "similarity_threshold": "not evaluated",
                "output_guard": "not applied"
            }
        }

    # Retrieval guard: Check question similarity
    dense_results = partD_retrieval.dense_retrieve(
        question,
        top_k=1
    )

    threshold = 0.25

    if not dense_results or dense_results[0]["score"] < threshold:
        return {
            "answer": "I don't have information about that. Please contact support.",
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": input_decision,
                "similarity_threshold": {
                    "score": dense_results[0]["score"] if dense_results else None,
                    "threshold": threshold,
                    "passed": False
                },
                "output_guard": "not applied"
            }
        }

    # Retrieve policy source IDs
    retrieved_sources = partD_retrieval.rerank_hybrid(
        question,
        top_k=10
    )

    sources = [
        result["doc_id"]
        for result in retrieved_sources
    ]

    # Generate grounded answer
    generated_answer = partD_retrieval.answer(
        question,
        threshold=threshold
    )

    # Output guard: Sanitize generated response
    final_answer = sanitize_output(generated_answer)

    return {
        "answer": final_answer,
        "refused": False,
        "sources": sources,
        "guardrail_decisions": {
            "input_guard": input_decision,
            "similarity_threshold": {
                "score": dense_results[0]["score"],
                "threshold": threshold,
                "passed": True
            },
            "output_guard": "applied"
        }
    }