# MP047: Used Two-Wheeler Price Predictor (Indore)

An end-to-end MLOps project that predicts the resale price of second-hand two-wheelers in Indore. The target is `resale_thousand_rs` (in thousand INR), and models are scored with **MAE**.

## Team Details

**Group ID:** G138  
**Problem ID:** MP047  
**Batch:** 37  
**Faculty:** Dr. Ravi Pratap  

| Enrolment No. | Name |
|---|---|
| S24CSEU1622 | PrinceTomar |
| S24CSEU1636 | PrathamKishor |
| S24CSEU1628 | DakshRathore |
| S24CSEU1651 | AayushBhatt |

## What This Project Does

1. Audits the raw data for known quality problems
2. Cleans the data
3. Trains candidate models and tracks them in **MLflow**
4. Monitors drift and retrains when needed
5. Serves predictions through a **FastAPI** service
6. Packages everything with **Docker** and **Kubernetes**

## Quick Start

```bash
git clone https://github.com/aayush31bhatt-dev/G138_MP047.git
cd G138_MP047
pip install -r requirements.txt
pytest
```

## Project Structure

| Path | Purpose |
|---|---|
| `params.yaml` | Settings for paths, cleaning rules, MLflow, training and monitoring |
| `src/bike_price/` | Main Python package: `config.py`, `data_audit.py`, `cleaning.py`, `train.py`, `monitoring.py`, `predict.py` |
| `app/main.py` | FastAPI service (`/health`, `/predict`) with Pydantic validation and JSON logging |
| `tests/` | Unit and API tests (`pytest` + `TestClient`) |
| `data/raw/` | DVC-tracked raw data (`train.csv.dvc`, `later.csv.dvc`) and `holdout_features.csv` |
| `mlflow.db` | SQLite store for MLflow tracking and the model registry |
| `models/model.joblib` | Current champion model used by the API |
| `k8s/` | Kubernetes Deployment and Service files |
| `Dockerfile`, `.dockerignore` | Container build for `mp047-api:1.0` |
| `.github/workflows/ci.yml` | GitHub Actions workflow that runs pytest on every push |
| `reports/findings.yaml` | Data audit, tracking and drift/retraining findings |
| `predictions/holdout_predictions.csv` | Final holdout predictions |

## Running the Pipeline

Run these steps in order from the project root.

**Step 1: Audit the raw training data (7 known data issues)**

```bash
python -m src.bike_price.data_audit
```

**Step 2: Clean the training data**

```bash
python -m src.bike_price.cleaning
```

**Step 3: Train v1 candidate models, log them to MLflow and register the v1 champion**

```bash
python -m src.bike_price.train
```

**Step 4: Check drift (PSI), compare MAE by group and retrain v2**

```bash
python -m src.bike_price.monitoring
```

**Step 5: Generate holdout predictions with the `@champion` model**

```bash
python -m src.bike_price.predict
```

**Step 6: Run the tests**

```bash
pytest
```

**Step 7: Start the API locally or in Docker**

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
docker build -t mp047-api:1.0 .
docker run -p 8000:8000 mp047-api:1.0
```

## Try the API

With the service running on port 8000:

```bash
curl http://localhost:8000/health
```

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age_years": 5, "km_driven": 30000, "engine_cc": 150, "owners": 1, "service_records": 3, "accidents": 0, "brand_tier": "mid", "city_zone": "North"}'
```

These are sample values. Change them to test other bikes.

## Key Findings

**Data quality audit** (`reports/findings.yaml`)

- `leaking_column`: `final_price_from_rc_transfer` is dropped before training and prediction
- `unit_mixup`: `km_driven` for `South` was recorded in thousand km (factor `0.001`) and is rescaled to km
- `sentinel_value`: `service_records == -1` (44 rows) is replaced with the training median
- `stuck_sensor`: `owners` was stuck from `2026-02-10` to `2026-02-23`, so those rows are excluded from training
- `spelling_variants`: `brand_tier` is standardised to 3 values (`budget`, `mid`, `premium`)
- `duplicate_rows` and `target_typos`: not found

**MLflow and monitoring**

- Experiment `mp047-used-bike-price`, registered model `mp047-bike-price-model`, both stored in `mlflow.db`
- Most drifted numeric feature between the cleaned `train.csv` and `later.csv`: `age_years` (`PSI = 5.4985`)
- Worst-served `city_zone` for v1 on `later.csv`: `North` (`MAE = 16.5066`)
- Retrained v2 cut the check MAE from `13.5703` to `8.3870`, which clears the 8% threshold, so it was promoted as `@champion` (version 2)

## API and Kubernetes

**Endpoints**

- `GET /health` returns `{"status": "ok"}`
- `POST /predict` takes `age_years`, `km_driven`, `engine_cc`, `owners`, `service_records`, `accidents`, `brand_tier` and `city_zone`
  - Returns HTTP `422` if `age_years > 30` or `engine_cc < 50` (Pydantic `Field` rules)
  - Writes one-line JSON logs to `stdout` with `event`, `prediction` and `latency_ms`

**Kubernetes** (`k8s/`)

- Deployment `mp047-api`: `replicas: 2`, image `mp047-api:1.0`, port `8000`, readiness and liveness probes on `/health`
- Service `mp047-svc`: maps port `80` to `8000`