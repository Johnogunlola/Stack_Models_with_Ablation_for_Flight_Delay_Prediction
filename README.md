# Stack_Models_with_Ablation_for_Flight_Delay_Prediction
Temporally Validated and Explainable Machine Learning for Flight Delay Prediction in Air Traffic Management

![Python](https://img.shields.io/badge/python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-LogReg%20%7C%20RF%20%7C%20MLP%20%7C%20Stacking-orange)
![Validation](https://img.shields.io/badge/validation-time--aware%20(train%202019--22%20%7C%20test%202024)-informational)
![Explainability](https://img.shields.io/badge/explainability-SHAP-purple)
![Status](https://img.shields.io/badge/status-research%20manuscript-lightgrey)


> An ensemble-based machine learning framework that classifies UK domestic flight delays from monthly Civil Aviation Authority (CAA) punctuality data (2019–2024) under strict time-aware validation (train 2019–2022, validate 2023, test 2024). It covers a binary task (delay > 15 min) and a four-class severity task, runs a feature-block ablation study, and uses SHAP to explain the models. Logistic Regression reaches ROC-AUC 0.995 on the binary task; an MLP reaches 94.3% accuracy and macro-F1 0.863 on severity.

**Manuscript:** *Temporally Validated and Explainable Machine Learning for Flight Delay Prediction in Air Traffic Management* — Ogunlola, Ojo, Akande, Ndifreke and Adesola, Research and Doctoral College, University of Greater Manchester, UK.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Data Sources](#data-sources)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Key Insights](#key-insights)
- [Proposed ATM Decision-Support Framework](#proposed-atm-decision-support-framework)
- [Conclusion](#conclusion)
- [Scope, Limitations and Reproducibility Notes](#scope-limitations-and-reproducibility-notes)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Key References](#key-references)
- [Citation](#citation)
- [Authors](#authors)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

**Background.** Delays impose large economic and operational costs on airlines and airports, and UK flight volumes collapsed in 2020–21 before rebounding to record levels by 2024. Models trained on pre-pandemic data can degrade under these shifts, so a delay model is only credible if it is validated forward in time, never with random splits, and if its predictions can be explained to the people who act on them.

**What this project does.**

- Predicts **UK domestic flight delays** from monthly CAA punctuality records covering January 2019 – December 2024.
- Solves two tasks: **Task A**, binary detection of a monthly average delay above 15 minutes, and **Task B**, four-class **delay severity**.
- Compares **Logistic Regression, Random Forest, a Multilayer Perceptron (MLP) and a stacked meta-learner**.
- Validates with a **chronological split** (train 2019–2022, validate 2023, hold out 2024) and **expanding-window cross-validation** with 95% confidence intervals. All imputation, encoding and scaling are fitted on training data only.
- Runs a **drop-block ablation** over six feature groups to show which engineered features carry the signal.
- Explains predictions with **SHAP** and proposes a **closed-loop decision-support framework** for airlines, air traffic control and airport operators.

**Who it is for.** Researchers benchmarking delay models under temporal validation, and ATM practitioners who need an interpretable, drift-aware baseline.

**Tech stack.** Python, pandas, NumPy, scikit-learn, SHAP, Matplotlib, Seaborn, ReportLab (PDF report). XGBoost, LightGBM and CatBoost are optional extras in the notebook.

![UK flights per year 2019–2024](images/fig1_total_flights_per_year.png)
*Total UK flights per year (2019–2024). Volumes fall sharply in 2020–2021 and recover through 2024, which is why temporal validation matters.*

---

## Objectives

1. Build a **leakage-safe** pipeline for UK flight-delay classification on monthly CAA data.
2. Compare linear, bagged-tree, neural and stacked models on a **binary** and a **multi-class severity** task.
3. Estimate **temporal transferability**: do cross-validation scores on 2019–2023 carry over to a held-out 2024?
4. Quantify the **marginal value of each feature block** (temporal, percentage bins, lags, rolling statistics, categorical identifiers, derived proxies).
5. Make predictions **interpretable** with SHAP and link them to operational actions.

---

## Data Sources

| Item | Detail |
|---|---|
| **Source** | UK Civil Aviation Authority (CAA), [UK flight punctuality statistics](https://www.caa.co.uk/data-and-analysis/uk-aviation-market/flight-punctuality/uk-flight-punctuality-statistics/2024/) |
| **Coverage** | January 2019 – December 2024, monthly |
| **Granularity** | One record per airport – route – airline – direction (arrival/departure) – month |
| **Delay profile** | Percentage-of-flights columns covering early arrivals, the late bands (0–15, 16–30, 31–60, 61–120, 121–180, 181–360 and over 360 min), cancelled and unmatched flights |
| **Target source** | Average delay (minutes) per record |
| **Expected file** | `Flight Punctuality Statistics UK (2019-2024).csv` (the yearly CAA files combined into one CSV) |
| **Terms** | Check the CAA's terms of use before redistributing the raw data. Do not commit it if redistribution is restricted. |

---

## Methodology

### 1. Data cleaning and preprocessing

- The reporting period (`YYYY/MM`) is parsed to a date and records are sorted chronologically.
- Duplicate records (same airport, route, airline, direction and period) are dropped. Rows with missing identifiers, or with no usable delay information, are removed.
- Percentage columns are clipped to [0, 100] and re-normalised to sum to 100 when a row is within 95–105; average delay is clipped to [0, 360] minutes.
- **Leakage-safe transforms**, fitted on the training partition only:
  - numeric features: median imputation, plus standardisation for LogReg and MLP;
  - categorical features: most-frequent imputation and one-hot encoding with an "unknown" category for unseen levels;
  - class weights: computed on the training data only.

### 2. Feature engineering

| Block | Contents |
|---|---|
| **TEMPORAL** | year, month, season (winter/spring/summer/autumn), linear time index (months since the first period) |
| **PERCENT BINS** | the delay/earliness percentage columns of the CAA record |
| **LAGS** | 1- and 3-month lags of average delay, plus lag-1 of the derived shares |
| **ROLLING** | backward-looking 3- and 6-month rolling means (computed on shifted data, so no look-ahead) |
| **CATEGORICAL** | airport, origin/destination country, route, airline, direction |
| **DERIVED** | on-time share, over-15-minute share, traffic-intensity proxy (equal to the over-15-minute share) |

Each airport–route–airline–direction tuple is treated as its own monthly time series. Records without a prior observation are dropped, because their lag features cannot be built.

### 3. Prediction tasks

- **Task A — binary:** `y = 1{ d > 15 min }`, where `d` is the monthly average delay.
- **Task B — severity (4 classes):** `0`: d ≤ 0 (on time or early) · `1`: 1–30 min (minor) · `2`: 31–60 min (moderate) · `3`: > 60 min (major).

### 4. Validation protocol

| Partition | Period | Use |
|---|---|---|
| **Train** | 2019 – 2022 | fitting and preprocessing statistics |
| **Validation** | 2023 | expanding-window cross-validation with the training period |
| **Test** | 2024 | held out; evaluated once, after refitting on 2019–2023 |

**Rolling (expanding-window) cross-validation:** each fold trains on all earlier data and validates on the next block, so a model is never scored on data older than its training set. Fold means are reported with 95% confidence intervals. In the notebook, the 60 months of 2019–2023 are split into seven contiguous blocks, giving six expanding folds.

### 5. Models

| Model | Configuration in the notebook |
|---|---|
| **Logistic Regression** | L2-regularised, class-weighted, `max_iter=500`, standardised inputs |
| **Random Forest** | 400 trees, class-weighted, unrestricted depth |
| **MLP** | ReLU, Adam, α = 1e-4, batch 256, lr 1e-3. Hidden layers (128, 64) for binary and (256, 128) for severity |
| **Stacked ensemble** | `StackingClassifier` with a logistic-regression meta-learner on base-model probabilities |
| *Optional extras* | XGBoost, LightGBM and CatBoost run if installed. They are not part of the manuscript's reported comparison. |

All random seeds are fixed (`RANDOM_STATE = 42`).

### 6. Ablation analysis

Six feature blocks are removed one at a time. The models are retrained without the block and compared with the full-feature baseline (`ALL`). Scenarios: `NO_TEMPORAL`, `NO_PERCENT_BINS`, `NO_LAGS`, `NO_ROLLING`, `NO_CATEGORICAL` and `NO_DERIVED`. The ablation runs on the **binary** task for LogReg, MLP and RF (plus the stacked model in the notebook). A positive Δ means that removing the block hurt performance.

### 7. Explainability

SHAP is used for global importance (mean |SHAP|), class-conditional beeswarm plots, dependence plots and local waterfall plots. The notebook uses `TreeExplainer` for tree models, `LinearExplainer` for logistic regression and `KernelExplainer` for the MLP, on up to 2,000 test samples.

---

## Evaluation Metrics

| Task | Metrics |
|---|---|
| **Binary (Task A)** | Accuracy, Precision, Recall, F1, **ROC-AUC** (threshold-independent ranking quality) |
| **Severity (Task B)** | Accuracy and **macro-averaged** Precision, Recall and F1, so rare but operationally important classes carry equal weight |
| **Stability** | Rolling-CV mean with a 95% confidence interval per metric |
| **Transferability** | 2024 test scores compared with the CV confidence intervals |
| **Ablation** | Δ accuracy (baseline minus ablated) per model, and Δ F1 per scenario |

---

## Results

### Binary task: delay > 15 min (2024 held-out test)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.9609** | 0.9450 | **0.9763** | **0.9604** | **0.9954** |
| MLP | 0.9533 | 0.9529 | 0.9509 | 0.9519 | 0.9926 |
| Random Forest | 0.9443 | 0.9414 | 0.9441 | 0.9427 | 0.9898 |
| Stacked ensemble | 0.9381 | **0.9587** | 0.9117 | 0.9346 | 0.9898 |

Logistic Regression is the strongest binary model, and stacking did not beat the best single learner.

### Severity task: four classes (2024 held-out test)

| Model | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 |
|---|---|---|---|---|
| **MLP** | **0.9431** | 0.8877 | 0.8409 | **0.8626** |
| Logistic Regression | 0.9057 | 0.7656 | **0.9157** | 0.8172 |
| Stacked ensemble | 0.9103 | 0.9005 | 0.7595 | 0.8157 |
| Random Forest | 0.9183 | **0.9146** | 0.7368 | 0.8050 |

The MLP has the best accuracy and macro-F1. Random Forest has the highest macro-precision but the lowest macro-recall, so it is conservative on some severity classes.

### Temporal stability: rolling-CV means with 95% CI

| Task | Model | Accuracy | F1 / Macro-F1 | ROC-AUC |
|---|---|---|---|---|
| Binary | Logistic Regression | 0.9717 (0.9644–0.9789) | 0.9516 | 0.9966 (0.9957–0.9975) |
| Binary | MLP | 0.9626 (0.9532–0.9720) | 0.9350 | 0.9938 |
| Binary | Random Forest | 0.9520 (0.9423–0.9617) | 0.9070 | 0.9916 |
| Severity | MLP | 0.9114 (0.8910–0.9318) | 0.8467 (0.8271–0.8663) | — |
| Severity | Random Forest | 0.8983 (0.8805–0.9162) | 0.7416 | — |
| Severity | Logistic Regression | 0.8422 (0.7941–0.8904) | 0.7840 | — |

Most 2024 test scores fall inside or close to their CV intervals. The exception is Logistic Regression's binary test accuracy (0.9609), which sits just below its CV lower bound (0.9644), a modest temporal degradation for the linear model.

![Rolling CV scores, binary task](images/fig2_rolling_cv_binary.png)
*Rolling-CV score distributions (accuracy, F1, ROC-AUC) for the binary task.*

### Ablation: which feature blocks matter?

Change in test accuracy, baseline `ALL` minus ablated (positive = removing the block hurt):

| Block removed | LogReg Δacc | MLP Δacc | RF Δacc | Mean Δacc |
|---|---|---|---|---|
| **NO_PERCENT_BINS** | **+0.1054** | **+0.1296** | **+0.0775** | **+0.1041** |
| NO_DERIVED | +0.0004 | +0.0005 | +0.0024 | +0.0011 |
| NO_LAGS | +0.0005 | −0.0006 | −0.0048 | −0.0016 |
| NO_TEMPORAL | −0.0007 | +0.0013 | +0.0803 | −0.0018* |
| NO_ROLLING | +0.0003 | −0.0005 | +0.0024 | −0.0019* |
| NO_CATEGORICAL | 0.0000 | −0.0054 | −0.0157 | −0.0069 |

\* Means for these two rows are reproduced as printed in the manuscript. They do not equal the arithmetic mean of the three per-model values, so use the per-model columns as the primary evidence.

![Ablation: change in F1 vs the full-feature baseline](images/fig3_ablation_delta_f1.png)
*Δ F1 against the `ALL` baseline on the test set. Removing the percentage-bin block causes the largest and most consistent drop.*

### Explainability (SHAP)

The manuscript reports **"Flights Cancelled Percent"** as the most influential feature, followed by short and medium delay-band variables (16–30 min). In the class-wise severity plot below, the largest contributions come from the early-arrival and late-band percentage columns.

![SHAP mean absolute importance](images/fig4_shap_bar_severity.png)
*Mean |SHAP| feature importance across severity classes (short, medium and long delay).*

### Descriptive findings

- **Season:** summer has the highest mean delay (17.1 min), 22.3% above winter (13.3 min). Spring and autumn sit at 12.4 and 13.0 min.
- **Airport size:** share of delayed flights is 59.1% at high-traffic airports (> 400,000 flights a year), 56.5% at medium-traffic and 42.0% at low-traffic airports (< 100,000).
- **Cancellations:** cancellation rate correlates with delay (r ≈ 0.4).

---

## Key Insights

1. **Simple beats complex on the binary task.** A regularised Logistic Regression outperforms the MLP, Random Forest and the stacked ensemble (ROC-AUC 0.9954), so a transparent model is enough for a > 15-minute screen.
2. **Non-linear models help for severity.** The MLP is best on the four-class task (macro-F1 0.8626) and is the most balanced across precision and recall.
3. **Stacking adds little.** When engineered features already carry the dominant signal, the base models make similar errors and a meta-learner has little to correct.
4. **Percentage-bin features dominate.** Removing them costs roughly 10 percentage points of accuracy, far more than any other block. Lags, rolling statistics, temporal indicators and derived proxies change accuracy by well under one point for most models. Random Forest's sensitivity to `NO_TEMPORAL` is the main exception.
5. **Categorical identifiers are not essential.** Dropping airport, route and airline slightly improves accuracy for some models, which suggests redundancy or noise for the binary task.
6. **Time-aware validation changes the picture.** Rolling CV gives conservative, realistic estimates and exposes a small degradation for the linear model on 2024.
7. **Summer congestion and hub traffic matter.** Delays rise in peak season and at high-traffic airports, which points to capacity constraints rather than weather alone.

---

## Conclusion

The study delivers a reproducible, temporally validated baseline for UK flight-delay classification, with ROC-AUC ≈ 0.995 for binary detection and about 94% accuracy for four-class severity, together with ablation and SHAP evidence for what drives the predictions. Stacking gives only marginal gains, and the percentage-bin features carry most of the predictive signal.

**Limitations (stated in the manuscript).** Single-country, monthly aggregated data; the target is a monthly *mean* delay, not individual flights; the COVID-era distribution shift complicates temporal generalisation; no real-time weather, trajectory or network-dependency data are used.

**Future work.** Add real-time weather, trajectory and network features; move to finer granularity; add drift monitoring and scheduled recalibration for deployment.

---


| Topic | Manuscript | Notebook |
|---|---|---|
| Hyperparameter tuning | Tuned within rolling CV | Fixed hyperparameters (listed above); the grid-search hook is unused (`param_grid=None`) |
| CV folds | Yearly expanding folds (e.g. train 2019 → test 2020) | Six expanding folds over equal-sized month blocks of 2019–2023 |
| CV confidence interval | 95% CI | mean ± 1.96·SE over six folds; a t-based interval would be wider |
| Stacking base learners | LogReg, RF, MLP probabilities from rolling-CV out-of-fold predictions | RF plus any installed XGBoost/LightGBM/CatBoost, with scikit-learn's internal (not time-aware) CV |
| Models | LogReg, RF, MLP, stack | Also trains XGBoost, LightGBM and CatBoost when installed |
| Percentage bins | Nine bins | Every column whose name contains `percent`, which may be broader than nine |
| Lags and rolling windows | Calendar-month lags | Lags are by observed row, so a skipped month shifts the lag |

**Known code caveats.**

- The ROC/PR plotting helper receives the tree-model feature matrix for every model, including those trained on scaled inputs, so the AUC values printed in the saved ROC/PR figure may not match the tabulated scores. Treat `binary_test_scores*.csv` as the reference.
- When LightGBM is installed, its test scoring and confusion matrices use the scaled matrix although it was trained on the unscaled one.
- The partial-dependence plot uses the first four feature names, not the top four by importance.

**Outputs.** The notebook writes tables to `artifacts/` and figures to `figs/` (including `figs/ablation_shap/`). The figures and numbers in this README come from the manuscript, so re-running may give slightly different values if library versions or the data file differ.

---

## Getting Started

```bash
# Clone the repository
git clone https://github.com/<your-username>/<Temporally Validated and Explainable Machine Learning for Flight Delay Prediction in Air Traffic Management>.git
cd <Stack_Models_with_Ablation_for_Flight_Delay_Prediction>

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

`requirements.txt` (core):

```text
numpy
pandas
scikit-learn
matplotlib
seaborn
shap
reportlab
jupyter
# optional, used if installed:
xgboost
lightgbm
catboost
```

**Data.** Download the CAA punctuality statistics (see [Data Sources](#data-sources)), combine the yearly files into `Flight Punctuality Statistics UK (2019-2024).csv`, and place it in `data/raw/`. Set `DATA_PATH` near the top of the notebook to match.

**Run.**

```bash
jupyter notebook notebooks/UK_Flight_Delay_with_Ablation_Analysis.ipynb
```

The notebook also runs in Google Colab. Run all cells in order: cleaning and features, then cross-validation and test evaluation, then the ablation suite with SHAP, then the PDF report. The SHAP step for the MLP uses `KernelExplainer` and is the slowest part.

---

## Repository Structure

```text
├── notebooks/
│   └── UK_Flight_Delay_with_Ablation_Analysis.ipynb   # full pipeline: cleaning → models → CV → ablation → SHAP → PDF
├── data/
│   └── raw/                  # CAA punctuality CSV (not committed if licence restricts)
├── artifacts/                # generated: test scores, CV confidence intervals, ablation results, summary.txt
├── figs/                     # generated: EDA, CV box plots, confusion matrices, ROC/PR, SHAP, ablation plots
│   └── ablation_shap/        # generated: per-model, per-scenario SHAP plots
├── images/                   # figures used in this README
├── final_analysis_report.pdf # generated PDF summary
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Key References

1. L. Carvalho *et al.*, "On the relevance of data science for flight delay research: A systematic review," *Transportation Reviews*, 41(4), 2021. [doi:10.1080/01441647.2020.1861126](https://doi.org/10.1080/01441647.2020.1861126)
2. J. Pineda-Jaramillo *et al.*, "Integrating multiple data sources for improved flight delay prediction using explainable machine learning," *Research in Transportation Business & Management*, 56, 2024. [doi:10.1016/j.rtbm.2024.101161](https://doi.org/10.1016/j.rtbm.2024.101161)
3. M. Beltman *et al.*, "Dynamically forecasting airline departure delay probability distributions for individual flights using supervised learning," *Journal of Air Transport Management*, 126, 2025. [doi:10.1016/j.jairtraman.2024.102788](https://doi.org/10.1016/j.jairtraman.2024.102788)
4. J. Yi *et al.*, "Flight delay classification prediction based on stacking algorithm," *Journal of Advanced Transportation*, 2021. [doi:10.1155/2021/4292778](https://doi.org/10.1155/2021/4292778)
5. B. Yu *et al.*, "Flight delay prediction for commercial air transport: A deep learning approach," *Transportation Research Part E*, 125, 2019. [doi:10.1016/j.tre.2019.03.012](https://doi.org/10.1016/j.tre.2019.03.012)
6. Z. Wang *et al.*, "Improving the spatial-temporal generalization of flight block-time prediction using the stacking method," *Transportation Research Part C*, 140, 2022. [doi:10.1016/j.trc.2022.103678](https://doi.org/10.1016/j.trc.2022.103678)
7. C. Bergmeir *et al.*, "A note on the validity of cross-validation for evaluating time series prediction," *Computational Statistics & Data Analysis*, 122, 2018. [doi:10.1016/j.csda.2018.01.012](https://doi.org/10.1016/j.csda.2018.01.012)
8. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017. [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)
9. UK Civil Aviation Authority, [UK Flight Punctuality Statistics](https://www.caa.co.uk/data-and-analysis/uk-aviation-market/flight-punctuality/uk-flight-punctuality-statistics/2024/).

---

## Citation

If you use this work, please cite the manuscript (update once published):

> O. J. Ogunlola, O. A. Ojo, A. O. Akande, D. N. Samuel and A. E. Adesola, "Temporally Validated and Explainable Machine Learning for Flight Delay Prediction in Air Traffic Management," manuscript, Research and Doctoral College, University of Greater Manchester, UK, 2026.

```bibtex
@unpublished{ogunlola2026temporally,
  author = {Ogunlola, John Olalere and Ojo, Olayinka Anthony and Akande, Afeez Oluwaseun and Samuel, Daniel Ndifreke and Adesola, Adedeji Edward},
  title  = {Temporally Validated and Explainable Machine Learning for Flight Delay Prediction in Air Traffic Management},
  year   = {2026},
  note   = {Manuscript. Venue and DOI to be added.}
}
```

---

## Authors

Research and Doctoral College, University of Greater Manchester, Bolton, United Kingdom.


**Contact:** open an issue on this repository, or email the lead author at johnogunlola@ieee.org.

---



## Acknowledgements

Thanks to the UK Civil Aviation Authority for publishing the punctuality statistics, and to the open-source communities behind scikit-learn, SHAP, pandas and Matplotlib. All authors contributed to the study design, methodology, analysis and reporting; John Ogunlola led the study design, analysis and framework, and Olayinka Ojo oversaw methodology and dataset curation.
