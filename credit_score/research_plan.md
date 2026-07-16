# Research Plan: Credit Score Classification

Dataset: [parisrohan/credit-score-classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) (Kaggle, CC0).
Baseline notebook: `01_baseline_eda_and_calibration.ipynb` (paired with `01_baseline_eda_and_calibration.py` via jupytext).

## 1. Problem framing

Predict `Credit_Score` in {Poor, Standard, Good} per customer-month record. Three properties drive every design choice:

1. **The classes are ordinal** (Poor < Standard < Good). Baselines treat them as nominal - this is unexploited signal, and misclassification costs are asymmetric (Poor -> Good is the expensive error in a lending setting).
2. **The data is a panel**: 12,500 customers x 8 monthly snapshots (Jan-Aug) in train; the unlabeled Kaggle test file is the *same* 12,500 customers in Sep-Dec. Any per-row evaluation that ignores customer identity leaks; the real deployment axis is time.
3. **Probabilities matter, not just argmax**: cutoffs, pricing, and expected-loss math consume P(class), so calibration is a first-class metric.

## 2. Where the baseline stands (measured, seed 42, customer-level 80/20 split)

| model | accuracy | balanced acc | macro F1 | log loss | OvR AUC |
|---|---|---|---|---|---|
| majority class | 0.529 | 0.333 | 0.231 | 16.98 | 0.500 |
| logistic regression | 0.658 | 0.641 | 0.637 | 0.738 | 0.819 |
| random forest (300 trees) | 0.710 | 0.701 | 0.693 | 0.642 | 0.865 |

Calibration of the forest: top-label ECE 0.024 raw, 0.009 after isotonic on a 20k-row customer-held-out split (log loss 0.647 -> 0.642, no accuracy cost). Two-step confusions are rare (Poor predicted Good: 6.9% of Poor rows; Good predicted Poor: 2.3%).

Established EDA facts to build on:

- Corruption is row-wise injected garbage; per-customer median/mode repair closes 100% of the gaps in train.
- Signal concentrates in delinquency (delays, delayed-payment counts), price/burden of credit (interest rate, outstanding debt, inquiries; Spearman |rho| 0.40-0.48), credit history length (+0.40), `Credit_Mix`, and `Payment_of_Min_Amount`. Occupation is flat (~4pp spread); loan *type* is flat given loan holding; income is weak (~+0.2).
- Relations are mostly monotone -> tree ensembles and monotonic constraints fit the domain.
- Class mix is stable across months; utilization is uninformative.

## 3. Data risks and open questions

- **Customer leakage** - solved via grouped splits; must stay mandatory in every experiment.
- **Temporal leakage** - unaddressed so far: the panel is ordered and the Kaggle test is strictly future months. Needs a time-based protocol (section 4).
- **`Credit_Mix` looks target-like** (Bad mix -> 60% Poor / 1.5% Good). It may be a bank-assigned quality label that is causally downstream of creditworthiness. Run an ablation without it to know how much headline metric depends on a possibly circular feature.
- **Static features repeat 8x per customer** - effective sample size for those features is 12,500, not 100,000. Confidence intervals must be computed at customer level (cluster bootstrap), not row level.
- **Cleaning is itself a model** - per-customer median repair assumes garbage is a within-customer minority. Quantify sensitivity: re-inject synthetic corruption at 2x rate and measure metric degradation; ablate each cleaning step.
- **Unlabeled test file** - cannot score it; use it for covariate-shift diagnostics (compare Sep-Dec feature distributions vs Jan-Aug) and for pseudo-labeling experiments only.

## 4. Evaluation protocol (freeze before experimenting)

1. **Primary CV**: 5-fold GroupKFold on `Customer_ID`, fixed seed. Report mean +/- std of: macro F1, balanced accuracy, log loss, OvR macro AUC, top-label ECE, per-class Brier.
2. **Temporal check**: train on Jan-Jun, validate on Jul-Aug (customer-disjoint variant too). Any model that wins in (1) but loses here is memorizing the period, not the pattern.
3. **Holdout discipline**: the current 20% customer holdout becomes a final-confirmation set, touched once per milestone.
4. **Cost-weighted score**: define a misclassification cost matrix (two-step errors weighted ~4x one-step; Poor->Good weighted above Good->Poor) and track expected cost alongside neutral metrics.
5. Cluster bootstrap (resample customers) for uncertainty on all reported deltas.

## 5. Workstreams

### W1. Features (highest expected value)
- Panel dynamics: within-customer month-over-month deltas and trends (debt slope, balance trend, delay trajectory, inquiry velocity); expanding-window aggregates using only past months (time-causal).
- Winsorize/log-transform heavy-tailed ratios; add `Debt_to_Income`-style interactions with interest rate.
- Loan portfolio: count by type, payday-loan flag, portfolio diversity.
- Categorical encoding: CV-safe target encoding for `Occupation`/`Payment_Behaviour` (verify it beats one-hot; drop Occupation if not).
- Candidate drops: utilization, loan-type one-hots (measured flat).

### W2. Models
- HistGradientBoosting / LightGBM / CatBoost with class weights; small hyperparameter budget (Optuna, <=100 trials, tuned on CV from section 4 only).
- Monotonic constraints on interest rate, delays, debt, inquiries (domain-aligned regularization; check metric cost).
- Ordinal formulations vs nominal: cumulative-link (ordered logit), CORAL-style binary decomposition (P(y>Poor), P(y>Standard)), and cost-sensitive nominal as the control.
- Keep the calibrated forest as the frozen reference; every candidate must beat it on macro F1 *and* not regress log loss/ECE.

### W3. Calibration and uncertainty
- Compare isotonic vs Platt vs temperature scaling per model family; GBMs are typically less calibrated than bagged forests, so expect bigger gains than the baseline showed.
- Calibration-set sizing study: the baseline measured isotonic *hurting* on a 1,500-customer subsample and helping at full size - find the knee (guides how much data to reserve).
- Conformal prediction sets (per-class coverage) as an uncertainty product: "Standard-or-Good" sets are actionable in lending.

### W4. Robustness, fairness, interpretability
- Slice metrics: by month, age band, occupation, income quartile; flag slices >2pp below aggregate.
- Corruption stress test (from section 3) and cleaning ablations.
- SHAP on the best GBM; verify explanation ranks match the monotone EDA story; document surprises.

### W5. Drift readiness
- Jan-Aug vs Sep-Dec (unlabeled test) covariate-shift report: PSI per feature, prediction-distribution shift of the frozen model.
- Define retraining triggers from those statistics (even though labels for Sep-Dec never arrive, the exercise mirrors production monitoring).

## 6. Prioritized backlog

| # | experiment | workstream | expected impact | effort |
|---|---|---|---|---|
| 1 | GroupKFold + temporal protocol harness | eval | correctness of everything after | S |
| 2 | LightGBM/HistGB with class weights | W2 | +3-6pp macro F1 over forest | S |
| 3 | Panel-dynamics features (deltas, trends) | W1 | largest single feature gain expected - measure | M |
| 4 | `Credit_Mix` ablation | risk | quantifies circularity risk | S |
| 5 | Ordinal decomposition vs nominal | W2/W3 | fewer two-step errors at same F1 | M |
| 6 | Calibration method x size study | W3 | honest probabilities per family | S |
| 7 | Cost-matrix decision layer + threshold tuning | W3 | direct business-metric gain | S |
| 8 | Corruption stress + cleaning ablation | W4 | trust in the pipeline | M |
| 9 | Slice/fairness report | W4 | deployment gate | S |
| 10 | Drift report vs Sep-Dec | W5 | monitoring blueprint | S |

Impact claims above are hypotheses to be measured against the section-4 protocol, not promises.

## 7. Definition of done for "baseline v2"

- Beats the calibrated forest on 5-fold grouped CV: macro F1 +3pp or more, log loss not worse, ECE <= 0.015.
- No temporal-split regression vs grouped CV beyond noise (cluster-bootstrap CI overlaps).
- Survives the `Credit_Mix` ablation with a documented delta.
- Slice report and reliability curves published in the notebook series (`02_...`, `03_...`, paired via jupytext like `01`).

## 8. Working conventions

- Notebooks are jupytext-paired (`.py` percent format is the source of truth; `.ipynb` carries outputs). `FAST=1` env var runs any notebook as a sub-minute smoke test on a 1,500-customer subsample - keep it working in every new notebook.
- Pandas is the DataFrame library for this project (explicit project choice).
- Fixed seeds (42) everywhere; grouped splits mandatory; measure before claiming.
