# MP047 — Used Two-Wheeler Price (Indore)

**Group ID:** G138  
**Problem ID:** MP047  
**Batch:** 37  
**Faculty:** Dr. Ravi Pratap  

## Group Members

| Enrolment No. | Name |
|---|---|
| S24CSEU1622 | PrinceTomar |
| S24CSEU1636 | PrathamKishor |
| S24CSEU1628 | DakshRathore |
| S24CSEU1651 | AayushBhatt |

## Overview

End-to-end MLOps pipeline for predicting second-hand two-wheeler resale prices (`resale_thousand_rs`, in thousand INR) in Indore, evaluated with MAE.

## Repository Layout

- `params.yaml`: Pipeline paths, cleaning rules, MLflow, training, and monitoring settings
- `src/bike_price/`: Modular Python package (`config.py`, `data_audit.py`, `cleaning.py`, `train.py`, `monitoring.py`, `predict.py`)
- `app/main.py`: FastAPI prediction service (`/health`, `/predict`) with Pydantic validation and JSON logging
- `tests/`: Unit and API tests (`pytest` + `TestClient`)
- `data/raw/`: DVC-tracked raw data (`train.csv.dvc`, `later.csv.dvc`) and `holdout_features.csv`
- `mlflow.db`: SQLite MLflow tracking store and model registry
- `models/model.joblib`: Active champion model bundle used by the API
- `k8s/`: Kubernetes Deployment and Service manifests
- `Dockerfile` & `.dockerignore`: Container packaging for `mp047-api:1.0`
- `.github/workflows/ci.yml`: Automated pytest workflow on push
- `reports/findings.yaml`: Data audit, tracking, and drift/retraining findings
- `predictions/holdout_predictions.csv`: Final holdout predictions

## Running the Pipeline

Install dependencies:

```bash
pip install -r requirements.txt
```

1. **Audit raw training data for the 7 data issues:**

```bash
python -m src.bike_price.data_audit
```

2. **Clean training data:**

```bash
python -m src.bike_price.cleaning
```

3. **Train candidate v1 models, log to MLflow, and register champion v1:**

```bash
python -m src.bike_price.train
```

4. **Run drift monitoring (PSI), group MAE analysis, and v2 retraining:**

```bash
python -m src.bike_price.monitoring
```

5. **Generate holdout predictions with the `@champion` model:**

```bash
python -m src.bike_price.predict
```

6. **Run tests:**

```bash
pytest
```

7. **Run the FastAPI service locally or with Docker:**

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
docker build -t mp047-api:1.0 .
docker run -p 8000:8000 mp047-api:1.0
```

## Key Findings & Pipeline Summary

- **Data quality audit (`reports/findings.yaml`):**
  - `leaking_column`: `final_price_from_rc_transfer` dropped before training/inference
  - `unit_mixup`: `km_driven` for `South` recorded in thousand km (`factor: 0.001`), rescaled to km
  - `sentinel_value`: `service_records == -1` (44 rows) imputed with training median
  - `stuck_sensor`: `owners` stuck from `2026-02-10` to `2026-02-23`, excluded from training
  - `spelling_variants`: `brand_tier` standardized to 3 canonical tiers (`budget`, `mid`, `premium`)
  - `duplicate_rows` & `target_typos`: not present
- **MLflow & monitoring:**
  - Experiment `mp047-used-bike-price` and registered model `mp047-bike-price-model` in `mlflow.db`
  - Most drifted numeric feature between cleaned `train.csv` and `later.csv`: `age_years` (`PSI = 5.4985`)
  - Worst-served `city_zone` for v1 on `later.csv`: `North` (`MAE = 16.5066`)
  - Retrained v2 reduced check MAE from `13.5703` to `8.3870` (over 8% threshold) -> promoted as `@champion` (version 2)

## API & Kubernetes Specification

- `GET /health`: returns `{"status": "ok"}`
- `POST /predict`: accepts `age_years`, `km_driven`, `engine_cc`, `owners`, `service_records`, `accidents`, `brand_tier`, `city_zone`
  - Rejects `age_years > 30` and `engine_cc < 50` with HTTP `422` via Pydantic `Field` constraints
  - Emits single-line JSON logs to `stdout` (`event`, `prediction`, `latency_ms`)
- Kubernetes (`k8s/`): Deployment `mp047-api` (`replicas: 2`, image `mp047-api:1.0`, port `8000`, readiness & liveness probes on `/health`) exposed via Service `mp047-svc` (`80 -> 8000`)
