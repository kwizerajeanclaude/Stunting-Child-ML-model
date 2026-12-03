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

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predictor import DEFAULT_MODEL_PATH, Predictor  # noqa: E402

UI_DIR = ROOT / "ui"
predictor = Predictor(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
bundle = predictor.bundle

app = Flask(__name__, static_folder=str(UI_DIR / "static"), static_url_path="/static")


@app.get("/")
def index():
    return send_from_directory(UI_DIR, "index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok", model_loaded=True, n_features=len(predictor.features))


@app.get("/api/model-info")
def model_info():
    m = bundle["metrics"]
    return jsonify(model=m["model"], threshold=predictor.threshold, test_metrics=m["test"],
                   validation_metrics=m["validation"], trained_at=bundle["trained_at"],
                   versions=bundle["versions"])


@app.get("/api/features")
def features():
    return jsonify(group_order=bundle["group_order"],
                   features=[{"name": f, **predictor.meta[f]} for f in predictor.features])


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
        results = predictor.predict(records)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(results[0] if single else results)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Stunting API on http://127.0.0.1:{port}  (UI at /, docs in README.md)")
    app.run(host="127.0.0.1", port=port, debug=False)
