"""Loads the model bundle and turns input records into predictions.

Shared by the Flask API (api/app.py) and the Streamlit app (streamlit_app.py).
"""

from __future__ import annotations

import math
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "models" / "stunting_model.joblib"


class Predictor:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH):
        self.bundle = joblib.load(model_path)
        self.model = self.bundle["model"]
        self.threshold = float(self.bundle["threshold"])
        self.features: list[str] = self.bundle["features"]
        self.meta: dict = self.bundle["metadata"]

    def risk_band(self, p: float) -> str:
        if p < self.threshold * 0.75:
            return "Low"
        if p < self.threshold:
            return "Moderate"
        return "High"

    def to_frame(self, records: list[dict]) -> tuple[pd.DataFrame, list[list[str]]]:
        """Validate records and fill missing features with training defaults."""
        rows, filled_all = [], []
        for i, rec in enumerate(records):
            if not isinstance(rec, dict):
                raise ValueError(f"record {i} must be an object")
            unknown = set(rec) - set(self.features)
            if unknown:
                raise ValueError(f"record {i}: unknown feature(s) {sorted(unknown)}")
            row, filled = {}, []
            for f in self.features:
                v = rec.get(f)
                if v is None or v == "" or (isinstance(v, float) and math.isnan(v)):
                    row[f] = self.meta[f]["default"]
                    filled.append(f)
                    continue
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    raise ValueError(f"record {i}: '{f}' must be numeric, got {rec[f]!r}") from None
                if not math.isfinite(v):
                    raise ValueError(f"record {i}: '{f}' must be a finite number")
                row[f] = v
            rows.append(row)
            filled_all.append(filled)
        return pd.DataFrame(rows, columns=self.features), filled_all

    def predict(self, records: list[dict]) -> list[dict]:
        X, filled = self.to_frame(records)
        probs = self.model.predict_proba(X)[:, 1]
        return [{
            "probability_stunted": round(float(p), 4),
            "prediction": int(p >= self.threshold),
            "label": "Stunted" if p >= self.threshold else "Not stunted",
            "risk_level": self.risk_band(float(p)),
            "threshold": round(self.threshold, 4),
            "defaults_used": f,
        } for p, f in zip(probs, filled)]
