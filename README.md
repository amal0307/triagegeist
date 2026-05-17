# Triagegeist

**AI-assisted emergency triage acuity prediction with a rigorous fairness audit.**

Submission for the *Triagegeist: AI in Emergency Triage* competition (Laitinen-Fredriksson Foundation, Kaggle, 2026).

---

## Clinical problem

Emergency-department triage assigns each arriving patient an acuity level (e.g. ESI 1-5) that determines the order and intensity of care. Errors — particularly *undertriage*, where a sicker patient is rated less urgent — translate directly into delayed care and preventable harm. Two facts motivate this project:

1. Inter-rater variability of ESI/MTS triage is well documented; routine concordance among nurses sits in the 60-80% range.
2. Systematic undertriage of specific demographic subgroups (women presenting with cardiac symptoms, Black patients, patients with public or no insurance) is an active patient-safety concern in the literature.

A model that (a) reproduces clinician acuity assignment from structured intake data and (b) makes its disagreements with clinicians transparent and auditable across subgroups could serve as a clinical decision-support layer rather than a replacement. That is the design goal here.

## What this project contains

- A reproducible NHAMCS-based pipeline that predicts five-level triage acuity (`IMMEDR`) from demographics, vitals, arrival mode, and coded reason-for-visit.
- Baselines (logistic regression, ordinal logistic regression) and a main LightGBM model.
- A **fairness audit** across sex, age band, race/ethnicity, and expected payer — reporting per-subgroup accuracy, undertriage rate, overtriage rate, and calibration.
- Calibrated probability outputs (isotonic regression) and per-class reliability diagrams.
- SHAP-based local and global explanations.
- A Streamlit demo that lets a clinician enter intake values and see (i) predicted acuity with calibrated probabilities, (ii) top SHAP drivers, (iii) the subgroup the patient falls into and the model's audited reliability for that subgroup.

## Repository layout

```
src/        Library code (data, models, eval, viz)
scripts/    CLI entrypoints (download, train, evaluate)
notebooks/  Exploratory and the final Kaggle submission notebook
app/        Streamlit demo
writeup/    Competition writeup and figures
tests/      Unit tests
```

## Data

Primary dataset: **NHAMCS** (National Hospital Ambulatory Medical Care Survey, CDC). Public; no credentialing required. See `data/README.md` for download instructions.

This project does **not** redistribute NHAMCS files. The `download_data.py` script fetches them from the CDC at runtime.

## Reproducing the results

```bash
# 1. Environment
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. Data (downloads ~50 MB from CDC)
python scripts/download_data.py --years 2019 2020 2021 2022

# 3. Train + evaluate
python scripts/train.py --config configs/default.yaml
python scripts/evaluate.py --run-dir runs/latest

# 4. Run the demo
streamlit run app/streamlit_app.py
```

All random seeds are fixed in `src/config.py`. Train/test splits are stratified on acuity and held out at the visit level.

## Tests

```bash
pytest tests/
```

## License

MIT — see `LICENSE`.

## Citation

If you build on this work please cite the writeup linked from the Kaggle competition page.