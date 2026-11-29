"""Unit tests for drift PSI calculation and model promotion logic."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.bike_price.config import load_params
from src.bike_price.monitoring import compute_psi, should_promote


def test_compute_psi_identical_and_shifted():
    rng = np.random.default_rng(0)
    ref = rng.normal(10.0, 2.0, size=500)
    same = rng.normal(10.0, 2.0, size=500)
    shifted = rng.normal(18.0, 2.0, size=500)

    psi_same = compute_psi(ref, same, bins=10)
    psi_shifted = compute_psi(ref, shifted, bins=10)

    assert psi_same < 0.1
    assert psi_shifted > 1.0


def test_should_promote_threshold():
    # Exact 8% improvement -> promote
    assert should_promote(10.0, 9.2, min_improvement=0.08) is True
    # Only 5% improvement -> keep
    assert should_promote(10.0, 9.5, min_improvement=0.08) is False
    # Non-positive baseline MAE should never promote
    assert should_promote(0.0, 0.0, min_improvement=0.08) is False


def test_compute_psi_handles_nans_and_constants():
    expected = np.array([1.0, 2.0, 3.0, np.nan, 4.0, 5.0])
    actual = np.array([1.0, np.nan, 2.0, 3.0, 4.0, 5.0])
    psi = compute_psi(expected, actual, bins=5)
    assert np.isfinite(psi)
    assert psi < 0.01

    constant = np.ones(50)
    assert compute_psi(constant, constant, bins=10) == 0.0
    assert compute_psi(np.array([]), actual, bins=10) == 0.0


def test_findings_and_holdout_predictions_artifacts():
    params = load_params("params.yaml")
    findings_path = Path(params["paths"]["findings_path"])
    with open(findings_path, "r", encoding="utf-8") as f:
        findings = yaml.safe_load(f)

    assert findings["group_id"] == "G138"
    assert findings["problem_id"] == "MP047"
    assert findings["monitoring"]["decision"] in {"promote", "keep"}
    assert findings["monitoring"]["most_drifted_feature"] in params["data"]["numeric_features"]

    holdout = pd.read_csv(params["paths"]["holdout_features"])
    preds = pd.read_csv(params["paths"]["predictions_path"])
    assert list(preds.columns) == ["record_id", "prediction"]
    assert len(preds) == len(holdout)
    assert (preds["record_id"] == holdout["record_id"]).all()
    assert not preds["prediction"].isna().any()
