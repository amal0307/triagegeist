# Notebooks

Two parallel tracks:

## Exploration (your working notebooks — keep private during dev)

Numbered for sequencing. Each is short and focused — long notebooks are hard to defend in review.

1. `01_data_acquisition.ipynb` — fetch NHAMCS, sanity-check row counts, schema.
2. `02_eda.ipynb` — distribution of `IMMEDR`, missingness per variable, vital-sign ranges, subgroup sizes.
3. `03_preprocessing.ipynb` — verify `clean_nhamcs` output; document choices (why drop sentinels, why clip implausible vitals to NaN not to bounds).
4. `04_baseline_models.ipynb` — multinomial + ordinal logistic regression. Establishes floor.
5. `05_gradient_boosting.ipynb` — LightGBM main model, hyperparameter notes, learning curves.
6. `06_rfv_features.ipynb` — value of patient-reported reason-for-visit codes (ablation).
7. `07_fairness_audit.ipynb` — **the headline**. Per-subgroup undertriage, severe undertriage, calibration, bootstrap CIs.
8. `08_calibration_uncertainty.ipynb` — reliability before/after isotonic calibration; per-subgroup calibration.
9. `09_explainability_shap.ipynb` — global importance, class-conditional SHAP, two case studies.

## Submission (the one Kaggle judges run)

`99_kaggle_submission.ipynb` — consolidated narrative notebook. Imports from `src/`. Each section maps directly to a writeup section.

### Skeleton for `99_kaggle_submission.ipynb`

```
1.  Title + abstract (markdown)
2.  Clinical motivation (markdown — undertriage harm, demographic disparities, decision-support framing)
3.  Data: NHAMCS overview, schema, missingness table
4.  Method
    4a. Cleaning + features
    4b. Modeling (baselines + LightGBM)
    4c. Calibration
    4d. Fairness audit design
5.  Results
    5a. Headline metrics table (accuracy, QWK, undertriage, severe undertriage)
    5b. Confusion matrix
    5c. Reliability curves before/after calibration
    5d. Subgroup audit table + barcharts
    5e. Disparity summary
    5f. Bootstrap CIs on headline disparities
    5g. SHAP global importance + two case studies
6.  Discussion
    6a. What the model gets right
    6b. Where it fails (and which failures matter clinically)
    6c. The label-bias problem: when subgroup disparity is the model vs. the human
    6d. Decision-support framing — not replacement
7.  Limitations
    7a. NHAMCS is a survey, not an EHR
    7b. IMMEDR is the human-assigned label and may itself be biased
    7c. No free-text triage notes (would change with MIMIC-IV-ED)
    7d. External validity to non-US systems
8.  Reproducibility — link to GitHub, commit SHA, seeds, command lines
9.  Conclusion
```

### When porting to Kaggle

- Upload NHAMCS files as a Kaggle Dataset (private during dev, public at submission). Update paths to `/kaggle/input/<dataset>/`.
- Run end-to-end on the Kaggle hosted environment to confirm zero errors before submitting.
- Set the notebook to **public** before the deadline.