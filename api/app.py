"""Stunting risk prediction API (Flask).

Endpoints
---------
GET  /api/health      -> service status
GET  /api/model-info  -> model name, threshold, test metrics
GET  /api/features    -> every feature with label, group, allowed values, default
POST /api/predict     -> one record (JSON object) or many (JSON list)

Any feature missing from a record is filled with its training default, so a
client can send only the fields it knows. The web UI is served at "/".

Run from the project root:
    python api/app.py
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "stunting_model.joblib"))
UI_DIR = ROOT / "ui"

bundle = joblib.load(MODEL_PATH)
MODEL = bundle["model"]
THRESHOLD = float(bundle["threshold"])
FEATURES: list[str] = bundle["features"]
META: dict = bundle["metadata"]

app = Flask(__name__, static_folder=str(UI_DIR / "static"), static_url_path="/static")


def risk_band(p: float) -> str:
    if p < THRESHOLD * 0.75:
        return "Low"
    if p < THRESHOLD:
        return "Moderate"
    return "High"


def to_frame(records: list[dict]) -> tuple[pd.DataFrame, list[list[str]]]:
    rows, filled_all = [], []
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"record {i} must be a JSON object")
        unknown = set(rec) - set(FEATURES)
        if unknown:
            raise ValueError(f"record {i}: unknown feature(s) {sorted(unknown)}")
        row, filled = {}, []
        for f in FEATURES:
            v = rec.get(f)
            if v is None or v == "":
                row[f] = META[f]["default"]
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
    return pd.DataFrame(rows, columns=FEATURES), filled_all


@app.get("/")
def index():
    return send_from_directory(UI_DIR, "index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok", model_loaded=True, n_features=len(FEATURES))


@app.get("/api/model-info")
def model_info():
    m = bundle["metrics"]
    return jsonify(model=m["model"], threshold=THRESHOLD, test_metrics=m["test"],
                   validation_metrics=m["validation"], trained_at=bundle["trained_at"],
                   versions=bundle["versions"])


@app.get("/api/features")
def features():
    return jsonify(group_order=bundle["group_order"],
                   features=[{"name": f, **META[f]} for f in FEATURES])


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify(error="Request body must be JSON"), 400
    single = isinstance(payload, dict)
    records = [payload] if single else payload
    if not isinstance(records, list) or not records:
        return jsonify(error="Send a JSON object or a non-empty list of objects"), 400
    if len(records) > 5000:
        return jsonify(error="At most 5000 records per request"), 400
    try:
        X, filled = to_frame(records)
    except ValueError as e:
        return jsonify(error=str(e)), 400

    probs = MODEL.predict_proba(X)[:, 1]
    results = [{
        "probability_stunted": round(float(p), 4),
        "prediction": int(p >= THRESHOLD),
        "label": "Stunted" if p >= THRESHOLD else "Not stunted",
        "risk_level": risk_band(float(p)),
        "threshold": round(THRESHOLD, 4),
        "defaults_used": f,
    } for p, f in zip(probs, filled)]
    return jsonify(results[0] if single else results)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Stunting API on http://127.0.0.1:{port}  (UI at /, docs in README.md)")
    app.run(host="127.0.0.1", port=port, debug=False)
