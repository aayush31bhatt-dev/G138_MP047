"""Data cleaning steps used for both training data and live prediction inputs.

The same rules are applied in training, in the API and in holdout predictions,
so the model always sees data in the same clean format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.bike_price.config import load_params


def normalize_brand_tier(
    series: pd.Series,
    aliases: dict[str, str] | None = None,
) -> pd.Series:
    """Tidy up brand_tier values and map short spellings to the 3 standard tiers.

    Removes extra spaces, lowercases the text, then replaces shorthand such as
    "bud." with "budget". If no aliases are given, a default mapping is used.
    """
    mapping = aliases or {"bud.": "budget", "pre.": "premium", "mid.": "mid"}
    cleaned = series.astype(str).str.strip().str.lower()
    return cleaned.replace(mapping)


def clean_dataframe(
    df: pd.DataFrame,
    params: dict[str, Any],
    service_median: float | None = None,
    is_training: bool = True,
) -> tuple[pd.DataFrame, float]:
    """Clean raw bike records.

    Returns the cleaned table and the median of service_records. At prediction
    time, pass the training median back in through service_median.
    """
    data_cfg = params["data"]
    cleaned = df.drop_duplicates().copy()

    # Remove the column that leaks the answer, so the model cannot cheat
    leaking_col = data_cfg["leaking_col"]
    if leaking_col in cleaned.columns:
        cleaned = cleaned.drop(columns=[leaking_col])

    # Remove stray spaces in city_zone first, because the unit fix below compares it
    cleaned["city_zone"] = cleaned["city_zone"].astype(str).str.strip()

    # Fix the unit mix-up: South recorded km_driven in thousand km (factor 0.001)
    unit_cfg = data_cfg["unit_fix"]
    unit_col = unit_cfg["column"]
    unit_zone = unit_cfg["zone"]
    unit_factor = float(unit_cfg["factor"])
    south_km_rows = (cleaned["city_zone"] == unit_zone) & (cleaned[unit_col] < 500)
    cleaned.loc[south_km_rows, unit_col] = cleaned.loc[south_km_rows, unit_col] / unit_factor

    # Standardise the different spellings of brand_tier
    cleaned["brand_tier"] = normalize_brand_tier(
        cleaned["brand_tier"], data_cfg.get("brand_aliases")
    )

    # Replace the placeholder value (-1) in service_records with the median
    sentinel_cfg = data_cfg["sentinel"]
    sentinel_col = sentinel_cfg["column"]
    sentinel_value = sentinel_cfg["value"]
    cleaned.loc[cleaned[sentinel_col] == sentinel_value, sentinel_col] = np.nan

    if service_median is None:
        service_median = float(cleaned[sentinel_col].median())
    cleaned[sentinel_col] = cleaned[sentinel_col].fillna(service_median)

    # In training only: drop rows from the period when the owners sensor was stuck
    if is_training and "date" in cleaned.columns:
        stuck_cfg = data_cfg["stuck_sensor"]
        in_stuck_window = (cleaned["date"] >= stuck_cfg["start_date"]) & (
            cleaned["date"] <= stuck_cfg["end_date"]
        )
        cleaned = cleaned.loc[~in_stuck_window].copy()

    return cleaned.reset_index(drop=True), service_median


def main() -> None:
    """Command-line entry point: python -m src.bike_price.cleaning"""
    params = load_params()
    raw_df = pd.read_csv(params["paths"]["raw_train"])
    cleaned_df, median_val = clean_dataframe(raw_df, params, is_training=True)

    out_path = Path(params["paths"]["cleaned_train"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(out_path, index=False)
    print(f"Cleaned train rows: {len(raw_df)} -> {len(cleaned_df)} (service_records median={median_val})")


if __name__ == "__main__":
    main()