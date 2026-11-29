"""Create the final holdout predictions using the @champion model from MLflow.

Reads the holdout features, applies the same cleaning used in training,
and saves one predicted price (in thousand INR) per record_id.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from src.bike_price.cleaning import normalize_brand_tier
from src.bike_price.config import load_params


def generate_holdout_predictions() -> Path:
    """Predict prices for the holdout set and save them as a CSV file.

    Returns the path of the saved predictions file.
    """
    params = load_params()
    paths = params["paths"]
    data_cfg = params["data"]
    mlflow_cfg = params["mlflow"]

    # Load the model currently marked as @champion in the MLflow registry
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    model_uri = f"models:/{mlflow_cfg['registered_model_name']}@champion"
    model = mlflow.sklearn.load_model(model_uri)

    holdout_df = pd.read_csv(paths["holdout_features"])
    feature_cols = data_cfg["numeric_features"] + data_cfg["categorical_features"]

    # Clean the inputs the same way as during training
    features = holdout_df[feature_cols].copy()
    features["brand_tier"] = normalize_brand_tier(
        features["brand_tier"], data_cfg.get("brand_aliases")
    )
    features["city_zone"] = features["city_zone"].astype(str).str.strip()

    # A price can't be negative, so clip at 0, then round to 2 decimals
    predicted_prices = np.clip(model.predict(features), 0.0, None)
    predictions_df = pd.DataFrame(
        {
            "record_id": holdout_df["record_id"],
            "prediction": np.round(predicted_prices, 2),
        }
    )

    out_path = Path(paths["predictions_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(out_path, index=False)
    print(f"Saved {len(predictions_df)} predictions to {out_path}")
    return out_path


def main() -> None:
    """Command-line entry point: python -m src.bike_price.predict"""
    generate_holdout_predictions()


if __name__ == "__main__":
    main()