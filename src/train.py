"""Train the champion model from the notebook and export it as a .joblib bundle.

Reproduces the notebook's final modelling step:
  * 70 / 15 / 15 stratified train / validation / test split (random_state=42)
  * Stacking ensemble (Decision Tree, Random Forest, SVM, XGBoost -> Logistic Regression)
  * Decision threshold chosen on the validation set to maximise F1

Usage (from the project root):
    python src/train.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import (EXCLUDE, FEATURES, GROUP_ORDER, KEY_FEATURES,  # noqa: E402
                      RECOVERED_LAMBDAS, TARGET)

DATA_PATH = ROOT / "data" / "stunting_final_clean.csv"
MODEL_PATH = ROOT / "models" / "stunting_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
SEED = 42


def inverse_yeo_johnson(x: float, lam: float) -> float:
    return (x * lam + 1) ** (1 / lam) - 1


def build_model(y_train: pd.Series) -> StackingClassifier:
    spw = (len(y_train) - y_train.sum()) / y_train.sum()
    estimators = [
        ("Decision Tree", DecisionTreeClassifier(max_depth=8, min_samples_split=10, min_samples_leaf=5,
                                                 class_weight="balanced", random_state=SEED)),
        ("Random Forest", RandomForestClassifier(n_estimators=400, max_depth=14, min_samples_split=4,
                                                 min_samples_leaf=2, class_weight="balanced", random_state=SEED)),
        ("SVM", SVC(C=2.5, class_weight="balanced", probability=True, random_state=SEED)),
        ("XGBoost", XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.03, scale_pos_weight=spw,
                                  random_state=SEED, eval_metric="logloss")),
    ]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        cv=5,
        n_jobs=-1,
    )


def scores(y_true, probs, threshold) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "accuracy": accuracy_score(y_true, preds),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probs),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def feature_metadata(X: pd.DataFrame) -> dict:
    """Describe every feature so the API/UI can offer valid values and defaults."""
    meta = {}
    for col in X.columns:
        label, group, value_labels = FEATURES.get(col, (col, "Other", None))
        values = np.sort(X[col].unique())
        is_integer = bool(np.all(np.mod(values, 1) == 0))
        options = []
        for i, v in enumerate(values):
            if value_labels and v in value_labels:
                text = value_labels[v]
            elif col in RECOVERED_LAMBDAS:
                text = str(int(round(inverse_yeo_johnson(v, RECOVERED_LAMBDAS[col]))))
            elif is_integer:
                text = str(int(v))
            else:
                text = f"Level {i + 1} of {len(values)}"
            options.append({"value": float(v), "label": text})

        if value_labels or len(values) <= 12:
            default = float(X[col].mode().iloc[0])
        else:  # observed value closest to the median
            default = float(values[np.abs(values - X[col].median()).argmin()])

        meta[col] = {
            "label": label,
            "group": group,
            "key": col in KEY_FEATURES,
            "constant": len(values) == 1,
            "default": default,
            "options": options,
        }
    return meta


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)

    X_train = X_train.drop(columns=EXCLUDE, errors="ignore")
    feature_names = list(X_train.columns)
    X_val, X_test = X_val[feature_names], X_test[feature_names]
    print(f"Train {X_train.shape}, validation {X_val.shape}, test {X_test.shape}")

    model = build_model(y_train)
    print("Training stacking ensemble (this takes a minute or two)...")
    model.fit(X_train, y_train)

    val_probs = model.predict_proba(X_val)[:, 1]
    test_probs = model.predict_proba(X_test)[:, 1]

    best_t, best_f1 = 0.5, 0.0
    for t in np.linspace(0.01, 0.99, 150):
        f1 = f1_score(y_val, (val_probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1

    metrics = {
        "model": "Stacking Ensemble (DT + RF + SVM + XGBoost -> Logistic Regression)",
        "threshold": best_t,
        "validation": scores(y_val, val_probs, best_t),
        "test": scores(y_test, test_probs, best_t),
        "n_train": len(X_train), "n_validation": len(X_val), "n_test": len(X_test),
    }
    print(json.dumps({k: metrics[k] for k in ("threshold", "test")}, indent=2, default=float))

    bundle = {
        "model": model,
        "threshold": best_t,
        "features": feature_names,
        "metadata": feature_metadata(X[feature_names]),
        "group_order": GROUP_ORDER,
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=float))
    print(f"Saved {MODEL_PATH.relative_to(ROOT)} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
