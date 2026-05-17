# Streamlit demo

Run after `scripts/train.py` and `scripts/evaluate.py` have produced a `runs/run-...` directory.

```bash
streamlit run app/streamlit_app.py
```

Three panels:

1. **Predicted acuity** — argmax over calibrated 5-class probabilities, with a barchart of the full distribution.
2. **Top SHAP drivers** — eight features pushing this patient toward the predicted class.
3. **Audited reliability for this patient's subgroup** — the model's measured undertriage / severe-undertriage rate on held-out patients sharing this patient's sex, age band, race/ethnicity, and payer. This is the clinically distinctive feature: probabilities are paired with a subgroup-specific reliability statement so the clinician knows when to trust the model.