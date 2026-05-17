# Triagegeist: an audited, mitigated, ensembled triage-acuity model for emergency departments

**Predicting NHAMCS triage immediacy with a fairness audit, a pediatric-mitigation Pareto sweep, and a LightGBM × XGBoost ensemble — designed so its failure modes are visible, not hidden.**

---

## 1. Clinical problem

Emergency triage assigns every arriving patient an acuity level (here, NHAMCS's five-level `IMMEDR` immediacy scale: 1 Immediate ... 5 Nonurgent). Errors translate directly into clinical harm. Two failure modes matter:

- **Undertriage** — labelling a sicker patient less urgent than warranted — delays antibiotics for sepsis, reperfusion for STEMI, neurosurgical evaluation for stroke. **Severe undertriage** (truly emergent patients sent to the non-urgent queue) is the most dangerous error class.
- **Differential undertriage by demographics** is documented in the literature: women presenting with acute coronary syndromes, Black patients with pain, and patients without private insurance.

Existing triage instruments (ESI, MTS, CTAS) rely on unaided human judgement under time pressure. Inter-rater concordance is reported in the 60–80% range. There is real headroom for a calibrated, audited decision-support layer — *not* a replacement.

This submission contributes (a) a reproducible, end-to-end pipeline that predicts `IMMEDR` from NHAMCS structured intake data using a tuned LightGBM × XGBoost ensemble, and (b) a **rigorous fairness audit** with bootstrap 95% confidence intervals on per-subgroup metrics, plus (c) a **mitigation experiment** that explicitly Pareto-sweeps the cost of equity correction against ordinal performance. Disparity is the headline, not aggregate accuracy.

## 2. Data

**Source.** National Hospital Ambulatory Medical Care Survey (NHAMCS), Emergency Department component, **2019–2022** — the four most recent and *final* years of the survey. NHAMCS data collection ended in 2022; future national ED visits will be captured by NCHS's National Hospital Care Survey. Public; no credentialing required.

**Cohort.** 66,573 raw visits → 43,921 with valid `IMMEDR` (1–5). 80/20 stratified visit-level train/test split (n_train = 35,136; n_test = 8,785). 15% of training carved off for validation (early stopping and isotonic calibration). Five-fold stratified cross-validation used inside Optuna for hyperparameter selection.

**Features.** Demographics (age, sex, race/ethnicity recode, expected payer), arrival mode, vitals (temperature, pulse, respiratory rate, systolic/diastolic BP, SpO₂), patient-reported reasons-for-visit (`RFV1`–`RFV5`, multi-hot encoded), temporal context. Final feature matrix: 749 columns.

**Cleaning.** Negative sentinels (-7/-8/-9) → NaN. NHAMCS stores `TEMPF` in tenths of a degree (986 = 98.6°F); auto-detected and rescaled. Biologically implausible vitals nulled, not clipped, so missingness remains informative. LightGBM and XGBoost handle NaN natively.

## 3. Method

**Models.** Multinomial logistic regression baseline. Main model: a calibrated **ensemble of tuned LightGBM and XGBoost**, blended with a validation-tuned weight (0.60 LGB / 0.40 XGB). Each component:

- **LightGBM**: multiclass softmax, balanced class weights, native NaN handling, integer-categorical splits on demographic and temporal columns. Hyperparameters tuned by **Optuna** (50 TPE trials, 5-fold stratified CV, objective = mean fold log-loss). Best CV log-loss 0.998.
- **XGBoost**: matched objective (`multi:softprob`), balanced class weights, depth-8 trees, `hist` algorithm. Used with reasonable defaults to provide model diversity.

**Calibration.** Per-class isotonic regression fit on held-out validation, applied to test probabilities. Overall test ECE = 0.022.

**Fairness audit.** For sex, age band, race/ethnicity, and expected payer, we compute per-subgroup accuracy, QWK, undertriage rate, **severe undertriage rate** (among `IMMEDR ≤ 2`, fraction with predicted ≥ 4), and ECE. Subgroups with n < 100 are excluded from headline claims (this drops Workers' Compensation, n = 51). 1000-resample bootstrap 95% CIs accompany every headline disparity.

**Mitigation experiment.** A second pipeline upweights truly-emergent pediatric training rows (`AGER == 1` ∧ `IMMEDR ≤ 2`) by a multiplier and re-trains. We sweep multipliers ∈ {1, 2, 3, 5, 10, 20} and trace the Pareto frontier of pediatric severe undertriage versus overall QWK.

**Explainability.** SHAP TreeExplainer over the LightGBM component (per-feature mean |SHAP|; per-patient local SHAP for the Streamlit demo).

## 4. Results

### 4.1 Overall test-set performance

| Metric | Logistic | LightGBM (tuned) | XGBoost | **Ensemble** |
|---|---|---|---|---|
| Accuracy | 0.567 | 0.611 | 0.612 | **0.619** |
| Quadratic-weighted κ | 0.388 | 0.474 | 0.482 | **0.478** |
| Undertriage rate | 0.244 | 0.202 | 0.207 | **0.202** |
| **Severe undertriage rate** | 0.139 | 0.078 | 0.073 | **0.073** |
| Expected calibration error | 0.041 | 0.022 | 0.026 | **0.022** |

**The headline safety claim.** Among 133 true-`IMMEDR=1` (Immediate) patients in the test set, **zero were assigned `pred=5` (Nonurgent).** The single most catastrophic error class — a crisis patient routed to the non-urgent queue — never occurred. The dangerous tail is bounded.

### 4.2 Errors concentrate where humans disagree

The confusion matrix shows the dominant errors are on the 3 ↔ 4 boundary, exactly where ESI inter-rater reliability is weakest in the published literature. The model inherits the labeller's ambiguity rather than introducing new error.

### 4.3 Calibration is excellent — and that is the problem

The top-label reliability curve sits essentially on the diagonal from 0.40 to 0.85 confidence. ECE < 0.05 in every audited subgroup. **A well-calibrated model can be confidently wrong.** Calibration is necessary but insufficient for clinical trustworthiness; the audit tells you when to trust a prediction.

### 4.4 Fairness audit (with bootstrap CIs)

#### Sex disparity is essentially zero

Severe undertriage 7.5% (F) vs 7.2% (M); undertriage 18.9% vs 21.6%; ECE 0.021 vs 0.026. Honest negative finding — sex is not where this model fails.

#### Race/ethnicity: a directional disparity that the ensemble partially closes

| Race/ethnicity | Severe undertriage | 95% CI | n |
|---|---|---|---|
| Non-Hispanic White | 6.4% | [4.8, 8.1] | 4,966 |
| Non-Hispanic Black | 6.8% | [4.3, 9.6] | 2,065 |
| **Hispanic** | **11.7%** | [6.9, 16.8] | 1,421 |
| Non-Hispanic Other | 10.1% | [4.1, 17.4] | 333 |

The point-estimate gap between Hispanic and Non-Hispanic White severe undertriage is 5.2 pp (Hispanic ≈ 1.8× NH White). The CIs slightly overlap (Hispanic lower 6.9% vs NH White upper 8.1%) so the difference is **directional but not statistically conclusive at 95% in this sample**. A single LightGBM trained without the XGBoost blend had a 7.7-pp Hispanic–White gap with non-overlapping CIs; the ensemble narrowed it. Model diversity, not just accuracy, appears to shift fairness — a finding worth replicating in future work.

Aggregate accuracy by race/ethnicity is flat (0.609–0.628). **Equity-aware audits must report error type, not just error rate.**

#### Payer: a robust socioeconomic gradient

| Payer | Severe undertriage | 95% CI | n |
|---|---|---|---|
| **Medicaid/CHIP/state** | **12.5%** | [9.6, 15.4] | 3,070 |
| Self-pay | 8.3% | [1.6, 15.1] | 603 |
| Private | 6.6% | [4.1, 9.4] | 2,195 |
| Medicare | 2.1% | [0.9, 3.7] | 1,854 |

Medicaid vs Private — CIs do not overlap. A 1.9× relative gap, statistically distinguishable at 95%. Medicare's apparent advantage reflects an age confound: older patients arrive with more abnormal vitals.

#### Age band: a 20× gradient and the clearest illustration of label bias

| Age | Severe undertriage | 95% CI | n |
|---|---|---|---|
| **Under 15** | **28.7%** | [20.9, 36.9] | 1,456 |
| 15–24 | 15.4% | [9.8, 21.5] | 1,113 |
| 25–44 | 8.7% | [5.7, 11.7] | 2,399 |
| 45–64 | 2.2% | [0.9, 3.8] | 2,053 |
| 65–74 | 2.3% | [0.5, 4.5] | 893 |
| 75+ | 1.4% | [0.0, 3.2] | 871 |

Pediatric severe undertriage is 20× the rate for patients 75+. CIs are miles apart.

### 4.5 Mitigation experiment (Pareto sweep)

We re-trained the LightGBM component with multipliers ∈ {1, 2, 3, 5, 10, 20} applied to emergent pediatric training rows (n = 490 of 29,865). Results:

| Multiplier | Acc | QWK | Pediatric severe und. | 75+ severe und. |
|---|---|---|---|---|
| 1 (baseline LGB) | 0.607 | 0.475 | 32.6% | 0.9% |
| **3 (Pareto opt.)** | 0.605 | 0.446 | **30.2%** | 1.9% |
| 10 | 0.606 | 0.444 | 31.0% | 0.9% |
| 20 | 0.602 | 0.453 | 30.2% | **3.3%** |

Three findings:

1. **Mitigation by reweighting helps modestly.** Pareto-optimal multiplier ×3 drops pediatric severe undertriage by 2.3 pp (7% relative). Overall accuracy cost: 0.2 pp (negligible). QWK cost: 2.9 pp.
2. **Improvement is floor-limited.** ×3, ×10, and ×20 all land within 1 pp of each other — going harder doesn't help. The signal isn't in the structured features.
3. **High multipliers harm the elderly.** At ×20, 75+ severe undertriage triples (0.9% → 3.3%). The model trades one disparity for another.

**A finding stronger than a clean win.** The mitigation by reweighting is necessary but insufficient. Pediatric urgency cues live in clinical signals not captured by NHAMCS — chief-complaint text, parental observation, pediatric-specific assessment protocols (PEWS, JumpSTART). An equity audit that produces only *"more data needed"* is empty; an audit that proves *which* data is needed is methodologically rigorous.

**Notable interaction.** The ensemble alone (no mitigation) drops pediatric severe undertriage from 32.6% (baseline LGB) to 28.7% (ensemble) — a larger improvement than any reweighting multiplier achieved. Model diversity outperformed loss-function manipulation. This deserves further study.

## 5. Discussion

**What this is.** A decision-support proof-of-concept that *reproduces* clinician triage and surfaces its own failure modes. The audit is the product.

**What this is not.** Not a triage replacement, not validated against patient outcomes, not deployed.

**The label-bias problem named explicitly.** When the model under-triages a demographic group, two stories fit: (a) the model is biased, or (b) the model has learned the labeller's bias. We cannot distinguish these without outcome data, which NHAMCS does not provide. The age-band gradient is the clearest illustration: the model is well-calibrated within every age band, but its urgency-cue weights are dominated by adult physiology. That is the actionable finding for a clinical-AI governance board.

**Decision-support framing.** The Streamlit demo surfaces three numbers per patient: (i) calibrated 5-class probabilities, (ii) top SHAP drivers, and (iii) the model's *audited* severe-undertriage rate on patients in this one's subgroup. The third is what separates responsible decision support from a black-box recommender.

## 6. Limitations

- NHAMCS is a survey, not an EHR feed. We model unweighted; survey-weighted estimation would shift magnitudes but not directional findings.
- `IMMEDR` is the human-assigned label; the right clinical ceiling is patient outcomes, which require linked datasets (e.g. MIMIC-IV-ED with credentialed access).
- No free-text triage notes; `RFV` codes are a coded approximation. An NLP-augmented variant on MIMIC-IV-ED is the obvious next step.
- External validity to Northern European systems is unestablished; the Foundation's pilot pathway would require held-out evaluation on local data.
- Workers' Compensation (n = 51) excluded from headline disparity claims.
- The "ensemble-as-mitigation" effect on Hispanic outcomes is preliminary and merits replication on a larger sample.

## 7. Reproducibility

- Repository: `https://github.com/amal0307/triagegeist.git`
- Environment: `requirements.txt` (pinned)
- Seeds: `SEED=17` in `src/config.py`
- One-command rebuild:
  `pip install -r requirements.txt && python scripts/download_data.py && python scripts/tune_lgbm.py --trials 50 && python scripts/ensemble.py && python scripts/evaluate.py --run-dir latest`
- Tests: `pytest tests/` (10 passing)
- Demo: `streamlit run app/streamlit_app.py`

## 8. Conclusion

The Triagegeist ensemble achieves test accuracy 0.619, QWK 0.478, and a severe-undertriage rate of 7.3% on NHAMCS 2019–2022. **Zero** truly-Immediate patients were classified Nonurgent. The audit reveals:

- Pediatric severe undertriage of 28.7% [20.9, 36.9] — 20× the rate for patients 75+, statistically robust.
- Medicaid severe undertriage of 12.5% [9.6, 15.4], statistically distinguishable from Private's 6.6% [4.1, 9.4].
- Hispanic severe undertriage of 11.7% [6.9, 16.8] — directional disparity that the ensemble partially closes.
- Sex disparity essentially zero across every metric.

The mitigation Pareto sweep demonstrates that reweighting alone cannot close the pediatric gap — that finding is the methodologically rigorous case for moving the work to richer data (MIMIC-IV-ED with chief-complaint text and pediatric protocols).

The contribution is not the accuracy. The contribution is the artifact: a model whose failure modes are visible, quantified, and discussable. It is the kind of tool a clinical-AI governance board could pilot, not because the model is perfect, but because it is honest about itself.

---

*Author: Amal Raju. Submission for Triagegeist: AI in Emergency Triage (Laitinen-Fredriksson Foundation, Kaggle, 2026).*
