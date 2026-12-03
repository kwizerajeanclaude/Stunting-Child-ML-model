# Child Stunting Risk App

Predicts the risk that a child under 5 is stunted, using Rwanda DHS 2025 data.
The model is the champion from the project notebook: a **stacking ensemble** of
Decision Tree, Random Forest, SVM and XGBoost, with a Logistic Regression on top.
Its decision threshold is tuned on the validation set to get the best F1 score.

## Folder layout

```
Stunting_App/
├── streamlit_app.py    Streamlit app (easiest to deploy)
├── .streamlit/config.toml
├── notebooks/stunting_model_development.ipynb   original Colab notebook
├── data/stunting_final_clean.csv                final clean dataset (input to ML)
├── src/
│   ├── features.py     feature labels, groups, value meanings
│   ├── predictor.py    loads the model and makes predictions (used by both apps)
│   ├── simple_form.py  the short plain-language questionnaire used by the Streamlit app
│   ├── build_value_maps.py  builds models/value_maps.json (raw numbers -> model scale)
│   └── train.py        retrains the model -> models/stunting_model.joblib
├── models/
│   ├── stunting_model.joblib   trained model bundle
│   └── metrics.json            validation and test metrics
├── api/app.py          Flask REST API (also serves the HTML UI in ui/)
├── ui/                 HTML interface for the Flask app
└── requirements.txt
```

## Quick start (Streamlit)

```powershell
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open http://localhost:8501 in a browser. The app has two tabs:

- **Check one child:** short plain-language questions about the child, the mother and the home. All other model inputs use their typical values.
  - Real numbers are typed in directly: age (months), birth weight (kg), months since the previous birth, years at school, mother's age at first birth, number of children and people in the home.
  - `models/value_maps.json` converts those numbers to the model's scale. It was built by `src/build_value_maps.py` from the raw survey extract `df_clean.parquet`, which has the same children in the same order as the clean CSV.
  - The parquet file is not needed to run the app.
  - Birth weight and breastfeeding are only used for children under 3, because the survey only recorded them for those children.
  - The answer handling is in `src/simple_form.py`.
  - The result shows a coloured gauge, the next step, and tips for healthy growth.
- **Check many children (CSV):** for health workers and researchers. Upload all model columns, see risk counts and a chart, and download the predictions. A template CSV is provided in the app.

## Deploy on Streamlit Community Cloud (free)

1. Push this folder to GitHub, including `models/stunting_model.joblib`.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, then choose this repository, the `main` branch and `streamlit_app.py` as the main file.
4. Under **Advanced settings**, pick the newest Python version offered.
5. Click **Deploy**. You get a public `*.streamlit.app` link in a few minutes.

`requirements.txt` pins scikit-learn and xgboost to the versions used to train the model. Keep those pins, or retrain with `python src/train.py` after changing them, or the saved model may fail to load.

## Flask API and HTML UI (optional)

```powershell
python api/app.py
```

Open http://127.0.0.1:5000.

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
  - The Streamlit app converts real numbers with `models/value_maps.json`.
  - The batch CSV upload and the API still expect values on the model's (transformed) scale.
  - Values beyond the notebook's outlier caps all count the same. For example, every birth weight below about 2.5 kg gives the same result.
- `v437`, `v438` and `v445` (mother's weight, height and BMI) have a single value in the clean dataset, so they have no effect on the model. The UI hides them.
- This is a screening aid, not a diagnosis.
