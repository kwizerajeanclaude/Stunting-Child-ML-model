"""Child Stunting Risk - Streamlit app.

Run locally:   streamlit run streamlit_app.py
Deploy:        push this repo to GitHub and point Streamlit Community Cloud at this file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from predictor import Predictor  # noqa: E402

st.set_page_config(page_title="Child Stunting Risk", page_icon="🩺", layout="wide")

BADGE = {"Low": "green", "Moderate": "orange", "High": "red"}


@st.cache_resource(show_spinner="Loading model…")
def load_predictor() -> Predictor:
    return Predictor()


predictor = load_predictor()
meta, features = predictor.meta, predictor.features
group_order = predictor.bundle["group_order"]
metrics = predictor.bundle["metrics"]["test"]
visible = [f for f in features if not meta[f]["constant"]]


def select(f: str, key_prefix: str = "f"):
    m = meta[f]
    values = [o["value"] for o in m["options"]]
    labels = {o["value"]: o["label"] for o in m["options"]}
    return st.selectbox(m["label"], values, index=values.index(m["default"]),
                        format_func=labels.get, key=f"{key_prefix}_{f}", help=f"DHS variable `{f}`")


def show_result(r: dict) -> None:
    p = r["probability_stunted"]
    color = BADGE[r["risk_level"]]
    st.markdown(f"### :{color}-background[{r['risk_level']} risk · {r['label']}]")
    st.metric("Estimated probability of stunting", f"{p:.1%}")
    st.progress(min(p, 1.0))
    st.caption(f"Decision threshold: {r['threshold']:.1%}")
    if r["prediction"]:
        st.warning("Above the threshold. Refer the child for height-for-age measurement and nutrition follow-up.")
    else:
        st.success("Below the threshold. Keep up routine growth monitoring.")


# ---------- sidebar ----------
with st.sidebar:
    st.header("About the model")
    st.write("Stacking ensemble (Decision Tree, Random Forest, SVM, XGBoost → Logistic Regression) "
             "trained on Rwanda DHS 2025 data for children under 5.")
    c1, c2 = st.columns(2)
    c1.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
    c2.metric("Recall", f"{metrics['recall']:.1%}")
    c1.metric("Precision", f"{metrics['precision']:.1%}")
    c2.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    st.caption("Scores on the held-out test set (15% of the data).")
    st.info("This is a screening aid, not a diagnosis. Stunting is confirmed by measuring "
            "the child's height-for-age.")

st.title("Child Stunting Risk")
st.caption("Screening estimate for children under 5, built from Rwanda DHS 2025 data")

tab_one, tab_batch = st.tabs(["Single child", "Batch (CSV upload)"])

# ---------- single prediction ----------
with tab_one:
    form_col, result_col = st.columns([2, 1], gap="large")
    with form_col:
        with st.form("child"):
            st.subheader("Key information")
            st.caption("These are the factors that matter most to the model. Every field starts at the most common value.")
            keys = [f for f in visible if meta[f]["key"]]
            cols = st.columns(3)
            inputs = {f: None for f in features}
            for i, f in enumerate(keys):
                with cols[i % 3]:
                    inputs[f] = select(f)

            st.subheader("More details")
            st.caption("Optional. Leave a field as it is to use the typical value.")
            for g in group_order:
                fs = [f for f in visible if meta[f]["group"] == g and not meta[f]["key"]]
                if not fs:
                    continue
                with st.expander(f"{g} ({len(fs)} field{'s' if len(fs) > 1 else ''})"):
                    gcols = st.columns(3)
                    for i, f in enumerate(fs):
                        with gcols[i % 3]:
                            inputs[f] = select(f)
            submitted = st.form_submit_button("Estimate risk", type="primary", use_container_width=True)

    with result_col:
        st.subheader("Result")
        if submitted:
            st.session_state["result"] = predictor.predict([inputs])[0]
        if "result" in st.session_state:
            show_result(st.session_state["result"])
        else:
            st.write("Fill in the form and click **Estimate risk**.")

# ---------- batch prediction ----------
with tab_batch:
    st.write("Upload a CSV with one row per child. Columns must use the DHS variable names "
             "on the same scale as the training data (`data/stunting_final_clean.csv`). "
             "Missing columns or empty cells get the typical value, and other columns are kept as they are.")
    template = pd.DataFrame([{f: meta[f]["default"] for f in features}])
    st.download_button("Download template CSV", template.to_csv(index=False), "stunting_template.csv", "text/csv")

    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        try:
            df = pd.read_csv(upload)
        except Exception as e:  # noqa: BLE001 - show any parse error to the user
            st.error(f"Could not read the CSV: {e}")
            st.stop()
        if df.empty:
            st.error("The file has no rows.")
            st.stop()
        if len(df) > 20000:
            st.error("At most 20,000 rows per upload.")
            st.stop()
        used = [c for c in df.columns if c in features]
        missing = [f for f in features if f not in df.columns]
        st.caption(f"{len(df)} rows · {len(used)} model columns found · "
                   f"{len(missing)} filled with typical values")
        try:
            results = predictor.predict(df[used].to_dict(orient="records"))
        except ValueError as e:
            st.error(str(e))
            st.stop()
        out = df.copy()
        out["probability_stunted"] = [r["probability_stunted"] for r in results]
        out["prediction"] = [r["label"] for r in results]
        out["risk_level"] = [r["risk_level"] for r in results]

        counts = out["risk_level"].value_counts()
        c1, c2, c3 = st.columns(3)
        c1.metric("High risk", int(counts.get("High", 0)))
        c2.metric("Moderate risk", int(counts.get("Moderate", 0)))
        c3.metric("Low risk", int(counts.get("Low", 0)))
        front = ["probability_stunted", "prediction", "risk_level"]
        st.dataframe(out[front + [c for c in out.columns if c not in front]], use_container_width=True)
        st.download_button("Download predictions", out.to_csv(index=False), "stunting_predictions.csv",
                           "text/csv", type="primary")
