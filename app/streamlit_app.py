"""Clinician-facing demo for Triagegeist.

A minimal Streamlit interface that lets a user enter intake values for a
patient and surfaces:
  1. Predicted acuity (1-5) with calibrated probabilities
  2. Top SHAP drivers for that prediction
  3. The subgroup the patient falls into and the model's *audited*
     undertriage rate for that subgroup — i.e. how trustworthy this
     particular prediction is, given who the patient is.

Run:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data.features import build_feature_matrix  # noqa: E402
from src.eval.explainability import shap_local  # noqa: E402
from src.eval.calibration import apply_isotonic  # noqa: E402

st.set_page_config(page_title="Triagegeist", layout="wide")


@st.cache_resource
def load_run(run_dir: Path):
    booster = lgb.Booster(model_file=str(run_dir / "model.lgb"))
    classes = np.load(run_dir / "classes.npy")
    calibrators = joblib.load(run_dir / "calibrators.joblib")
    bundle = joblib.load(run_dir / "feature_bundle.joblib")
    audit = pd.read_csv(run_dir / "audit.csv") if (run_dir / "audit.csv").exists() else None
    feature_names = json.loads((run_dir / "feature_names.json").read_text(encoding="utf-8"))
    return booster, classes, calibrators, bundle, audit, feature_names


def _latest_run_dir() -> Path:
    pointer = config.RUNS_DIR / "latest.txt"
    if not pointer.exists():
        st.error("No trained run found. Run `python scripts/train.py` first.")
        st.stop()
    return config.RUNS_DIR / pointer.read_text().strip()


def patient_form() -> pd.DataFrame:
    st.sidebar.header("Patient intake")
    age = st.sidebar.slider("Age", 0, 100, 55)
    sex = st.sidebar.selectbox("Sex", [(1, "Female"), (2, "Male")], format_func=lambda x: x[1])[0]
    race = st.sidebar.selectbox("Race / Ethnicity",
        [(1, "Non-Hispanic White"), (2, "Non-Hispanic Black"), (3, "Hispanic"), (4, "Other")],
        format_func=lambda x: x[1])[0]
    payer = st.sidebar.selectbox("Expected payer",
        [(1, "Private"), (2, "Medicare"), (3, "Medicaid/CHIP"), (5, "Self-pay"), (7, "Other")],
        format_func=lambda x: x[1])[0]
    arrems = 1 if st.sidebar.checkbox("Arrived by EMS", value=False) else 2

    st.sidebar.subheader("Vitals")
    tempf = st.sidebar.number_input("Temp (°F)", 90.0, 110.0, 98.6)
    pulse = st.sidebar.number_input("Pulse (bpm)", 20, 250, 88)
    respr = st.sidebar.number_input("Resp. rate (bpm)", 4, 80, 18)
    bpsys = st.sidebar.number_input("Systolic BP", 40, 260, 130)
    bpdias = st.sidebar.number_input("Diastolic BP", 20, 200, 80)
    popct = st.sidebar.number_input("SpO₂ %", 40, 100, 97)
    pain = st.sidebar.slider("Pain (0-10)", 0, 10, 4)

    ager = 1 if age < 15 else 2 if age < 25 else 3 if age < 45 else 4 if age < 65 else 5 if age < 75 else 6

    row = pd.DataFrame([{
        "AGE": age, "AGER": ager, "SEX": sex, "RACERETH": race, "PAYTYPER": payer,
        "ARREMS": arrems,
        "TEMPF": tempf, "PULSE": pulse, "RESPR": respr,
        "BPSYS": bpsys, "BPDIAS": bpdias, "POPCT": popct, "PAIN": pain,
        "RFV1": np.nan, "RFV2": np.nan, "RFV3": np.nan, "RFV4": np.nan, "RFV5": np.nan,
        "VMONTH": 6, "VDAYR": 3, "ARRTIME": 1430, "YEAR": 2022,
        config.TARGET: 3,
    }])
    return row


def main():
    st.title("Triagegeist — emergency triage decision support")
    st.caption("Acuity prediction with calibrated probabilities and an audited per-subgroup reliability panel.")

    run_dir = _latest_run_dir()
    booster, classes, calibrators, bundle, audit, feature_names = load_run(run_dir)

    row = patient_form()
    X, _, _ = build_feature_matrix(row, for_tree=True, bundle=bundle)
    X = X[feature_names]

    proba = booster.predict(X)
    proba_cal = apply_isotonic(proba, calibrators)
    pred_idx = int(np.argmax(proba_cal, axis=1)[0])
    pred_class = int(classes[pred_idx])

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader(f"Predicted acuity: {pred_class} — {config.ACUITY_LABELS[pred_class]}")
        prob_df = pd.DataFrame({
            "Acuity": [f"{int(c)} — {config.ACUITY_LABELS[int(c)]}" for c in classes],
            "Probability (calibrated)": proba_cal[0],
        }).sort_values("Acuity")
        st.bar_chart(prob_df.set_index("Acuity"))

    with col2:
        st.subheader("Top drivers (SHAP)")
        import shap
        explainer = shap.TreeExplainer(booster)
        local = shap_local(explainer, X, top_k=8, class_idx=pred_idx)
        st.dataframe(local, hide_index=True, use_container_width=True)

    st.subheader("Audited reliability for this patient's subgroup")
    if audit is None:
        st.info("Run scripts/evaluate.py to produce the fairness audit table.")
    else:
        sg_vals = {
            "sex":            "Female" if row["SEX"].iloc[0] == 1 else "Male",
            "age_band":       {1:"Under 15", 2:"15-24", 3:"25-44", 4:"45-64", 5:"65-74", 6:"75+"}.get(int(row["AGER"].iloc[0]), "Unknown"),
            "race_ethnicity": {1:"Non-Hispanic White", 2:"Non-Hispanic Black", 3:"Hispanic", 4:"Non-Hispanic Other"}.get(int(row["RACERETH"].iloc[0]), "Unknown"),
            "payer":          {1:"Private", 2:"Medicare", 3:"Medicaid/CHIP/state", 5:"Self-pay", 7:"Other"}.get(int(row["PAYTYPER"].iloc[0]), "Unknown"),
        }
        rows = []
        for var, val in sg_vals.items():
            match = audit[(audit["subgroup_var"] == var) & (audit["subgroup_value"] == val)]
            if len(match):
                m = match.iloc[0]
                rows.append({
                    "Subgroup": f"{var} = {val}",
                    "n in test": int(m["n"]),
                    "Accuracy": f"{m['accuracy']:.3f}",
                    "Undertriage": f"{m['undertriage_rate']:.3f}",
                    "Severe undertriage": f"{m['severe_undertriage_rate']:.3f}" if pd.notna(m["severe_undertriage_rate"]) else "—",
                })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("Reliability is the model's audited error rate on patients like this one in the held-out test set. Treat predictions for subgroups with high undertriage rates with extra caution.")


if __name__ == "__main__":
    main()