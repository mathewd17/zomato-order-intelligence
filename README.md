# Zomato Order Intelligence Platform

An end-to-end machine learning and AI project built using synthetic Zomato-style order data. The platform combines delivery-time prediction, cancellation-risk estimation, customer intelligence, and an AI-powered support assistant.

## Project Objectives

The project addresses four major business problems:

1. **Delivery-time prediction:** Estimate delivery time using order, restaurant, and operational features.
2. **Cancellation-risk prediction:** Identify orders with a higher probability of cancellation to support proactive intervention.
3. **Customer intelligence:** Perform customer segmentation, anomaly detection, and restaurant recommendations.
4. **Customer support:** Build a support assistant with retrieval, triage, and guardrails.

The solution also includes API serving, Docker packaging, release gates, structured logging, drift monitoring, fairness evaluation, privacy assessment, model documentation, and human oversight.

## Technology Stack

- Python 3.12
- Pandas, NumPy, Scikit-learn
- XGBoost
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- ChromaDB
- FastAPI and Pydantic
- Docker
- Matplotlib and Seaborn

## Repository Structure

```text
zomato-order-intelligence/
├── app/                 # FastAPI application and schemas
├── data/                # Synthetic datasets and generated data
├── docs/                # Model cards, decisions and verification log
├── experiments/         # Experiment tracking
├── guardrails/          # Input and output guardrails
├── logs/                # Prediction logs
├── mlops/               # Monitoring, drift detection and release gates
├── models/              # Trained model artifacts
├── prompts/             # LLM prompts and evaluation rubrics
├── reports/             # Part A–E reports and evaluation results
├── scripts/             # Project execution scripts
├── src/                 # Reusable data cleaning and feature engineering
├── tests/               # API and load tests
├── Dockerfile
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
cd zomato-order-intelligence
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the Python path

Windows PowerShell:

```powershell
$env:PYTHONPATH="."
```

Run the following commands from the repository root.

## Reproduction Workflow

### Part A — Data Foundation and Statistical Audit

```bash
python data/generate_data.py
python scripts/partA_split.py
python scripts/partA_merge.py
```

**Expected result:** Synthetic datasets are generated, cleaned, split, and enriched with restaurant and customer information.

### Part B — Predictive Modelling

```bash
python scripts/partB_eta.py
python scripts/partB_cancel.py
python scripts/partB_neural.py
```

**Expected result:** ETA regression, cancellation-risk classification, and neural-network challenger experiments are completed and evaluated.

### Part C — Customer Intelligence

```bash
python scripts/partC.py
```

**Expected result:** Customer segmentation, anomaly detection, and recommendation outputs are generated.

### Part D — Support Assistant

```bash
python scripts/partD_build_index.py
python scripts/partD_triage.py
python scripts/partD_retrieval.py
python scripts/partD_input_guard.py
python scripts/partD_output_guard.py
```

**Expected result:** The support knowledge index, triage results, retrieval evaluations, and guardrail evaluations are generated.

### Part E — Serving, MLOps and Responsible AI

```bash
python scripts/partE_fairness.py
python scripts/partE_oversight.py
python mlops/pipeline_gates.py
python mlops/drift.py
```

**Expected result:** Fairness and oversight reports are generated, release gates are evaluated, and feature drift is monitored.

### API and Load Testing

```bash
python tests/api_checks.py
python tests/load_test.py
```

**Expected result:** API endpoints, input validation, prediction consistency, guardrails, and monitoring behaviour are tested.

> Note: The reproduction workflow assumes the required datasets, model artifacts, and dependencies are available. Some stages may require model downloads or previously generated artifacts.

## Running the API

From the repository root, activate the virtual environment and configure `PYTHONPATH`.

Start the FastAPI application:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The API will be available at:

- Application: http://localhost:8000
- Swagger documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health
- API information: http://localhost:8000/info

Available endpoints:

| Endpoint | Purpose |
|---|---|
| `/health` | Application health check |
| `/info` | Model and application information |
| `/predict/eta` | Delivery-time prediction |
| `/predict/cancel-risk` | Cancellation-risk prediction |
| `/support/ask` | Customer support assistant |
| `/monitoring` | Prediction monitoring metrics |

## Docker Deployment

Build the Docker image:

```bash
docker build -t zomato-order-intelligence .
```

Run the container:

```bash
docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence
```

Verify the application:

```bash
curl http://localhost:8000/health
```

## Free-Tier and Local Development Choices

The project uses open-source Python libraries and locally stored model artifacts. No paid cloud infrastructure is required for the core workflow.

- Python-based machine learning models are trained and served locally.
- Open-source Hugging Face and Sentence Transformers components are used for NLP and retrieval workflows.
- ChromaDB provides local vector storage.
- Docker is used for containerization and deployment.
- FastAPI provides the model-serving interface.

## Reports and Documentation

Detailed implementation results and evaluations are available under `reports/`.

Responsible AI and operational documentation are available under `docs/`:

- `model_card_eta.md`
- `model_card_cancel_risk.md`
- `decisions.md`
- `verification_log.md`

## Key Outcomes

The project demonstrates an end-to-end machine learning workflow covering:

- Data cleaning, validation, and exploratory analysis.
- Regression and classification modelling.
- Model comparison and evaluation.
- Customer segmentation and anomaly detection.
- Retrieval-augmented customer support.
- API development and Docker deployment.
- Automated release gates and monitoring.
- Data drift detection.
- Fairness, privacy, and human oversight.

---

**Disclaimer:** This is an educational project built using synthetic data. Model outputs are not intended for production business decisions without validation on real operational data.