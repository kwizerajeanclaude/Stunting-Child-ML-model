# Child Stunting Risk App

Predicts the risk that a child under 5 is stunted, using Rwanda DHS 2025 data.
The model is the champion from the project notebook: a **stacking ensemble** of
Decision Tree, Random Forest, SVM and XGBoost, with a Logistic Regression on top.
Its decision threshold is tuned on the validation set to get the best F1 score.

## Folder layout

```
Stunting_App/
├── notebooks/stunting_model_development.ipynb   original Colab notebook
├── data/stunting_final_clean.csv                final clean dataset (input to ML)
├── src/
│   ├── features.py     feature labels, groups, value meanings
│   └── train.py        retrains the model -> models/stunting_model.joblib
├── models/
│   ├── stunting_model.joblib   trained model bundle
│   └── metrics.json            validation and test metrics
├── api/app.py          Flask REST API (also serves the UI)
├── ui/                 web interface (index.html + static/)
└── requirements.txt
```

## Quick start

```powershell
pip install -r requirements.txt
python api/app.py
```

Open http://127.0.0.1:5000 in a browser.

To retrain and regenerate the `.joblib` file, run `python src/train.py`. It takes about 1–2 minutes.

## The .joblib bundle

`joblib.load("models/stunting_model.joblib")` returns a dict:

| key | content |
|---|---|
| `model` | fitted `StackingClassifier` |
| `threshold` | decision threshold (probability ≥ threshold → stunted) |
| `features` | the 55 input columns, in order |
| `metadata` | per feature: label, group, allowed values, default |
| `metrics` | validation and test scores |

```python
import joblib, pandas as pd
b = joblib.load("models/stunting_model.joblib")
X = pd.DataFrame([{f: b["metadata"][f]["default"] for f in b["features"]}])
p = b["model"].predict_proba(X)[:, 1]
print(p, p >= b["threshold"])
```

## API

| method | path | purpose |
|---|---|---|
| GET | `/api/health` | service status |
| GET | `/api/model-info` | model, threshold, metrics |
| GET | `/api/features` | features with allowed values and defaults |
| POST | `/api/predict` | predict one record (object) or many (list) |

Any feature you leave out is filled with its typical training value. The response lists those under `defaults_used`.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/api/predict -ContentType "application/json" -Body '{"v190": 1, "b4": 1, "v025": 2}'
```

Example response:

```json
{"probability_stunted": 0.61, "prediction": 1, "label": "Stunted",
 "risk_level": "High", "threshold": 0.5625, "defaults_used": ["hw1", "..."]}
```

## Test performance (held-out 15%)

ROC AUC 0.697 · Recall 59.1% · Precision 41.4% · F1 0.487 · Accuracy 66.8%.
See `models/metrics.json` for the full numbers.

## Important notes

- **Input scale.** The clean CSV stores several continuous variables after the notebook's Yeo-Johnson transformation, so the model expects values on that scale.
  - Child age (`hw1`), mother's education years (`v133`) and wall material (`v128`) were converted back, and the UI shows their real values.
  - The other transformed variables (birth weight, birth interval, breastfeeding months, household size, etc.) are shown as ordered levels from lowest to highest.
  - To accept raw values for these too, the preprocessing has to be retrained inside the pipeline from the raw `RDHS2025_cleaned_final.csv`.
- `v437`, `v438` and `v445` (mother's weight, height and BMI) have a single value in the clean dataset, so they have no effect on the model. The UI hides them.
- This is a screening aid, not a diagnosis.
