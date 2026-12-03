"""Child Stunting Risk - Streamlit app.

Run locally:   streamlit run streamlit_app.py
Deploy:        push this repo to GitHub and point Streamlit Community Cloud at this file.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from predictor import Predictor  # noqa: E402
from simple_form import (BIRTH_DETAILS_MAX_AGE, BREASTFEEDING, SCHOOL_LEVELS,  # noqa: E402
                         SECTIONS, WEALTH, ValueMaps, build_record)

st.set_page_config(page_title="Child Growth Check", page_icon="🌱", layout="wide")

COLORS = {"Low": "#1e9e6a", "Moderate": "#f2a516", "High": "#e04f3f"}
SECTION_COLORS = {"child": "#2f80ed", "mother": "#b04fd6", "home": "#f2994a"}

RESULT_TEXT = {
    "Low": ("🟢", "Low chance of stunting",
            "The answers look like those of children who are growing well."),
    "Moderate": ("🟡", "Some chance of stunting",
                 "Some answers are linked to slower growth. Keep a close eye on the child's growth."),
    "High": ("🔴", "High chance of stunting",
             "Many answers are linked to stunting. Please take the child to a health centre to measure height and weight."),
}
TIPS = [
    ("📏", "Measure the child's height and weight regularly at the health centre."),
    ("🤱", "Breastfeed only for the first 6 months, then keep breastfeeding with other food up to 2 years."),
    ("🥚", "From 6 months, give a variety of foods every day: eggs, beans, vegetables, fruit, milk, meat or fish."),
    ("💉", "Keep vaccinations up to date."),
    ("💧", "Use clean drinking water and wash hands with soap to prevent diarrhoea."),
]

CSS = """
<style>
.block-container { padding-top: 1.5rem; max-width: 1200px; }
.hero {
  background: linear-gradient(120deg, #0f8b6c 0%, #2bb58f 55%, #8fd9b6 100%);
  color: #fff; border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;
  box-shadow: 0 6px 24px rgba(15,139,108,.25);
}
.hero h1 { color: #fff; margin: 0; font-size: 2rem; }
.hero p { margin: 6px 0 0; font-size: 1.05rem; opacity: .95; }
.sec-title { display: flex; align-items: center; gap: 10px; font-size: 1.15rem; font-weight: 700; margin: 2px 0 8px; }
.sec-title .dot { width: 36px; height: 36px; border-radius: 50%; display: grid; place-items: center; font-size: 1.2rem; }
.st-key-sec_child  { border-top: 6px solid #2f80ed !important; background: #ffffff; }
.st-key-sec_mother { border-top: 6px solid #b04fd6 !important; background: #ffffff; }
.st-key-sec_home   { border-top: 6px solid #f2994a !important; background: #ffffff; }
.st-key-result_box { background: #ffffff; }
.result-head { font-size: 1.35rem; font-weight: 800; margin: 4px 0 2px; text-align: center; }
.result-sub { text-align: center; color: #4a5a56; margin: 0 0 6px; }
.pill { display: inline-block; padding: 3px 12px; border-radius: 999px; color: #fff; font-weight: 700; font-size: .85rem; }
.tip { display: flex; gap: 10px; align-items: flex-start; padding: 8px 10px; border-radius: 10px; background: #ffffff; border-left: 4px solid #2bb58f; margin-bottom: 6px; }
.tip span:first-child { font-size: 1.2rem; }
.stat { background: #ffffff; border-radius: 14px; padding: 14px; text-align: center; border: 1px solid #dbe8e4; }
.stat b { display: block; font-size: 1.6rem; color: #0f8b6c; }
.stat small { color: #4a5a56; }
.stButton button[kind="primary"] { font-size: 1.1rem; padding: .7rem 0; border-radius: 12px; }
</style>
"""


@st.cache_resource(show_spinner="Loading model…")
def load():
    return Predictor(), ValueMaps()


def arc(cx, cy, r, a0, a1):
    """SVG arc from fraction a0 to a1 of a half circle (0 = left, 1 = right)."""
    t0, t1 = math.pi * (1 - a0), math.pi * (1 - a1)
    x0, y0 = cx + r * math.cos(t0), cy - r * math.sin(t0)
    x1, y1 = cx + r * math.cos(t1), cy - r * math.sin(t1)
    return f"M {x0:.1f} {y0:.1f} A {r} {r} 0 0 1 {x1:.1f} {y1:.1f}"


def gauge(p: float | None, threshold: float, color: str = "#9fb3ad") -> str:
    """Half-circle gauge. p=None draws the empty state (no needle, '?')."""
    cx, cy, r = 150, 150, 110
    zones = [(0, threshold * 0.75, COLORS["Low"]), (threshold * 0.75, threshold, COLORS["Moderate"]),
             (threshold, 1, COLORS["High"])]
    bands = "".join(f'<path d="{arc(cx, cy, r, a, b)}" stroke="{c}" stroke-width="24" fill="none" opacity=".25"/>'
                    for a, b, c in zones)
    if p is None:
        value, needle = "?", ""
    else:
        t = math.pi * (1 - p)
        mx, my = cx + r * math.cos(t), cy - r * math.sin(t)
        value = f"{p:.0%}"
        needle = (f'<path d="{arc(cx, cy, r, 0, max(p, 0.005))}" stroke="{color}" stroke-width="24" fill="none" '
                  f'stroke-linecap="round"/><circle cx="{mx:.1f}" cy="{my:.1f}" r="9" fill="#fff" '
                  f'stroke="#1d2b28" stroke-width="3"/>')
    return f"""
<svg viewBox="0 0 300 175" width="100%" style="max-width:340px;display:block;margin:0 auto">
  {bands}
  {needle}
  <text x="{cx}" y="{cy - 8}" text-anchor="middle" font-size="44" font-weight="800" fill="{color}">{value}</text>
  <text x="38" y="170" text-anchor="middle" font-size="12" fill="#4a5a56">Low</text>
  <text x="262" y="170" text-anchor="middle" font-size="12" fill="#4a5a56">High</text>
</svg>"""


predictor, value_maps = load()
metrics = predictor.bundle["metrics"]["test"]
st.markdown(CSS, unsafe_allow_html=True)

st.markdown("""<div class="hero"><h1>🌱 Child Growth Check</h1>
<p>Answer a few simple questions to see if a child under 5 may be at risk of stunting (being too short for their age).</p></div>""",
            unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 💡 What is stunting?")
    st.write("A child is **stunted** when they are much shorter than other children of the same age. "
             "It is usually caused by poor nutrition and repeated illness, especially in the first 2 years.")
    st.markdown("### 🎯 How reliable is this tool?")
    st.write(f"Out of every 10 children who are stunted, this tool flags about **{round(metrics['recall'] * 10)}**. "
             f"It was built using information from about 6,700 children in Rwanda (DHS 2025).")
    st.warning("This is a **guide, not a diagnosis**. Only measuring the child's height at a health centre can confirm stunting.")

tab_check, tab_batch = st.tabs(["🧒 Check one child", "📂 Check many children (CSV)"])

# ---------------- single child ----------------
with tab_check:
    left, right = st.columns([3, 2], gap="large")
    def section(key: str):
        icon, title = SECTIONS[key]
        box = st.container(border=True, key=f"sec_{key}")
        box.markdown(f'<div class="sec-title"><span class="dot" style="background:{SECTION_COLORS[key]}22">'
                     f'{icon}</span>{title}</div>', unsafe_allow_html=True)
        return box

    def radio(label: str, options: list[str], default: str, key: str, help: str | None = None) -> str:
        return st.radio(label, options, index=options.index(default), horizontal=True, key=key, help=help)

    with left:
        a = {}
        with section("child"):
            c1, c2 = st.columns(2)
            a["age_months"] = c1.number_input("Child's age (months)", 0, 59, 24, step=1, key="age",
                                              help="Children under 5 only: 0 to 59 months.")
            a["sex"] = c2.radio("Boy or girl?", ["Boy", "Girl"], horizontal=True, key="sex")

            under3 = a["age_months"] <= BIRTH_DETAILS_MAX_AGE
            c1, c2 = st.columns(2)
            unknown_weight = c2.checkbox("Not weighed / don't know", key="bw_unknown", disabled=not under3)
            a["birth_weight_kg"] = c1.number_input(
                "Weight at birth (kg)", 0.8, 6.0, 3.2, step=0.1, format="%.1f", key="bw",
                disabled=unknown_weight or not under3, help="Look at the child's health card. Example: 3.2")
            if unknown_weight:
                a["birth_weight_kg"] = None

            c1, c2 = st.columns(2)
            a["first_child"] = c2.checkbox("This is the mother's first child", key="first")
            a["birth_gap_months"] = c1.number_input(
                "Months since the previous child was born", 7, 290, 36, step=1, key="gap",
                disabled=a["first_child"], help="Time between the birth of the older brother/sister and this child.")

            a["breastfeeding"] = radio("Breastfeeding", BREASTFEEDING, BREASTFEEDING[0], "bf") if under3 \
                else BREASTFEEDING[0]
            if not under3:
                st.caption("ℹ️ Weight at birth and breastfeeding are only used for children under 3 years.")
            c1, c2 = st.columns(2)
            with c1:
                a["measles"] = radio("Measles vaccine?", ["Yes", "No"], "Yes", "measles")
            with c2:
                a["diarrhoea"] = radio("Diarrhoea in the last 2 weeks?", ["No", "Yes"], "No", "diarrhoea")

        with section("mother"):
            a["school_level"] = radio("Highest school level", list(SCHOOL_LEVELS), "Primary", "school_level")
            max_years = SCHOOL_LEVELS[a["school_level"]][2]
            if max_years:
                a["years_at_level"] = st.number_input(
                    f"Years completed in {a['school_level'].lower()}", 0, max_years, max_years, step=1,
                    key=f"years_{a['school_level']}",
                    help=f"From 0 to {max_years}. Put {max_years} if she finished this level, "
                         "0 if she did not finish the first year.")
            else:
                a["years_at_level"] = 0
            c1, c2 = st.columns(2)
            a["first_birth_age"] = c1.number_input("Age when she had her first child", 12, 45, 21, step=1, key="fb")
            a["living_children"] = c2.number_input("Number of living children", 1, 13, 3, step=1, key="kids",
                                                   help="Including this child.")

        with section("home"):
            a["wealth"] = radio("Family's living standard", list(WEALTH), "Middle", "wealth",
                                help="Think about income, house and belongings compared with other families in Rwanda.")
            c1, c2 = st.columns(2)
            a["household_size"] = c1.number_input("People living in the home", 2, 30, 5, step=1, key="hh",
                                                  help="Count everyone, including the child.")
            with c2:
                a["electricity"] = radio("Electricity at home?", ["Yes", "No"], "Yes", "elec")
            a["residence"] = radio("Where does the family live?", ["Town or city", "Village / countryside"],
                                   "Village / countryside", "residence")

        problems = []
        if not a["first_child"] and a["living_children"] < 2:
            problems.append("The mother has more than one child, so 'Number of living children' should be at least 2.")
        if a["first_child"] and a["living_children"] > 1:
            problems.append("If this is the mother's first child, 'Number of living children' should be 1.")
        for p in problems:
            st.warning(p)
        submitted = st.button("🔍  Check the child", type="primary", use_container_width=True, disabled=bool(problems))

    with right:
        if submitted:
            st.session_state["result"] = predictor.predict([build_record(a, value_maps)])[0]
            st.session_state["result_answers"] = dict(a)
        res = st.session_state.get("result")
        with st.container(border=True, key="result_box"):
            if res is not None and st.session_state.get("result_answers") != a:
                st.info("✏️ Answers changed. Press **Check the child** again to update the result.")
            if res is None:
                st.markdown("#### 📋 Your result will appear here")
                st.write("Answer the questions on the left, then press **Check the child**.")
                st.markdown(gauge(None, predictor.threshold), unsafe_allow_html=True)
            else:
                level = res["risk_level"]
                icon, head, sub = RESULT_TEXT[level]
                st.markdown(gauge(res["probability_stunted"], predictor.threshold, COLORS[level]), unsafe_allow_html=True)
                st.markdown(f'<p class="result-head" style="color:{COLORS[level]}">{icon} {head}</p>'
                            f'<p class="result-sub">{sub}</p>', unsafe_allow_html=True)
                if res["prediction"]:
                    st.error("👉 Next step: visit a health centre to measure the child's height and weight.")
                else:
                    st.success("👉 Keep going to the health centre for regular growth checks.")

        st.markdown("#### 🌟 Tips for healthy growth")
        st.markdown("".join(f'<div class="tip"><span>{i}</span><span>{t}</span></div>' for i, t in TIPS),
                    unsafe_allow_html=True)

# ---------------- batch ----------------
with tab_batch:
    st.info("For health workers and researchers. Upload a CSV with one row per child, using the DHS variable "
            "names on the same scale as `data/stunting_final_clean.csv`. Missing columns or empty cells get the typical value.")
    meta, features = predictor.meta, predictor.features
    template = pd.DataFrame([{f: meta[f]["default"] for f in features}])
    st.download_button("⬇️ Download template CSV", template.to_csv(index=False), "stunting_template.csv", "text/csv")

    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        try:
            df = pd.read_csv(upload)
        except Exception as e:  # noqa: BLE001 - show any parse error to the user
            st.error(f"Could not read the CSV: {e}")
            st.stop()
        if df.empty or len(df) > 20000:
            st.error("The file must have between 1 and 20,000 rows.")
            st.stop()
        used = [c for c in df.columns if c in features]
        try:
            results = predictor.predict(df[used].to_dict(orient="records"))
        except ValueError as e:
            st.error(str(e))
            st.stop()
        out = df.copy()
        out.insert(0, "risk_level", [r["risk_level"] for r in results])
        out.insert(0, "probability_stunted", [r["probability_stunted"] for r in results])

        counts = out["risk_level"].value_counts()
        cols = st.columns(3)
        for col, level in zip(cols, ["High", "Moderate", "Low"]):
            col.markdown(f'<div class="stat"><b style="color:{COLORS[level]}">{int(counts.get(level, 0))}</b>'
                         f'<small>{level} risk</small></div>', unsafe_allow_html=True)
        st.bar_chart(counts.reindex(["Low", "Moderate", "High"], fill_value=0).rename("children"),
                     color="#0f8b6c")
        st.dataframe(out, use_container_width=True,
                     column_config={"probability_stunted": st.column_config.ProgressColumn(
                         "Chance of stunting", min_value=0.0, max_value=1.0, format="percent")})
        st.download_button("⬇️ Download predictions", out.to_csv(index=False), "stunting_predictions.csv",
                           "text/csv", type="primary")
