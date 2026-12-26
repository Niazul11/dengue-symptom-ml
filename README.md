# Symptom-based early detection of dengue infection using machine learning in Bangladesh

[![CI](https://github.com/Niazul11/dengue-symptom-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Niazul11/dengue-symptom-ml/actions/workflows/ci.yml)

Code, results and figures for the manuscript **"Symptom-based early detection of dengue infection using machine learning in Bangladesh"** (submitted).

Five classifiers (Decision Tree, Random Forest, XGBoost, LightGBM and an artificial neural network) are trained on interview answers from 1,018 patients tested for dengue at Dhaka Medical College Hospital: 630 dengue-positive ward inpatients and 388 dengue-negative outpatients. All of them were interviewed after their test result was known, so the scores describe how well reported symptoms separate known outcomes, not accuracy before testing. The evaluation is leakage-aware, with grouped splits and nested cross-validation. Sensitivity analyses measure how much of the accuracy depends on answers that may be recalled after diagnosis.

**Authors:** Abir Hasan<sup>†</sup> ([ORCID](https://orcid.org/0009-0006-0182-402X)), Md. Niazul Islam Naim<sup>†</sup> ([ORCID](https://orcid.org/0009-0007-5771-2964)), Md. Moinul Islam, Aminul Haque
Department of Computer Science and Engineering, Daffodil International University, Dhaka, Bangladesh
<sup>†</sup> These authors contributed equally to this work.

---

## Main results

### Held-out set (198 responses: 118 positive, 80 negative; threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Decision Tree | 95.96 | 97.41 | 95.76 | 96.58 |
| Random Forest | 97.47 | 97.48 | 98.31 | 97.89 |
| XGBoost | 98.99 | 99.15 | 99.15 | 99.15 |
| LightGBM | 98.99 | 99.15 | 99.15 | 99.15 |
| **ANN** (primary) | **98.99** | **99.15** | **99.15** | **99.15** |

Values are percentages for the dengue-positive class. In this final run, the ANN was chosen as the primary model by training-set cross-validation before the held-out responses were scored; the held-out set had been seen during earlier development (see Limitations).

### Nested cross-validation (5 outer folds × 3 repeats, all 1,018 responses): ANN

| Predictor set | Predictors | Accuracy (%) | F1 (%) | AUC |
|---|---:|---:|---:|---:|
| All predictors | 22 | 97.8 | 98.2 | 0.994 |
| S1: without fatigue, appetite loss, fever days, temperature | 18 | 94.6 | 95.6 | 0.978 |
| S2: S1 without the pain ratings | 14 | 78.9 | 82.9 | 0.858 |
| S3: demographics, residence, exposure (negative control) | 7 | 60.0 | 71.1 | 0.565 |

Results for every model and set are in [`results/additional/nested_summary.csv`](results/additional/nested_summary.csv).

> **Platform note.** The held-out results above come from the original run on Windows. Re-running on Linux with the same pinned versions gives identical predicted labels for every model except XGBoost, where two borderline responses (probabilities 0.47–0.56) flip and accuracy becomes 97.98%. In nested cross-validation, results move slightly between computers for XGBoost (mean accuracy 97.08% stored, 97.44% in a rerun) and the ANN (97.83% and 97.79%); the other three models are identical. In the reduced predictor sets the same two models moved by at most 0.7 percentage points.

---

## Dataset

The data are published on Mendeley Data under **CC BY 4.0**:

> Md. Niazul Islam Naim and Abir Hasan (2026). *Early detection of dengue infection using machine learning: A survey dataset from Bangladesh.* Mendeley Data, V1. https://doi.org/10.17632/t2h5528tc4.1

For convenience, the cleaned file and cleaning log are copied unchanged into [`data/`](data/). See [`data/README.md`](data/README.md) for the variable list and checksums. Timestamps, consent responses and data-entry roles are not part of the public release.

In the released file, 14 blank or invalid temperatures were filled with a median computed from all records. The code resets these 14 values to missing **in memory** (positions taken from `Cleaning_Log.csv`) before any model is fitted. Imputation is then learned inside each training fold. The CSV on disk is never modified.

---

## Repository structure

```
.
├── run.py                  # trains and evaluates the five models (fixed 820/198 split)
├── verify.py               # reloads saved models, checks predictions, recomputes metrics
├── analysis_plan.json      # predictors, grids, seed and checks for the main models
├── requirements.txt
├── data/
│   ├── Dengue_Cleaned_Research_Data_v1.csv
│   ├── Cleaning_Log.csv
│   ├── fixed_split.csv     # train / held-out allocation with group hashes
│   └── README.md
├── analysis/
│   ├── nested.py           # nested repeated grouped CV for one predictor set
│   ├── evaluate.py         # per-fold metrics, AUC, Brier score, net benefit
│   ├── table1.py           # participant characteristics by outcome (Table 3)
│   ├── shap_ann.py         # Kernel SHAP for the ANN on the held-out set
│   ├── extra.py            # intervals, McNemar, thresholds, correlations, calibration, permutation importance
│   └── make_figures.py     # figures 1–7 (PDF and PNG)
├── results/
│   ├── metrics.csv, holdout_predictions.csv, selected_parameters.json, ...
│   ├── tuning/             # every candidate's cross-validation score
│   └── additional/         # nested CV, sensitivity sets, SHAP, decision curves, participant table (Table 3)
└── figures/
```

`models/` is created by `run.py`. The fitted models are not stored in the repository because serialized model files can execute code when loaded. Retrain them locally instead.

---

## Method summary

- **Predictors:** 22 interview fields covering demographics, residence, exposure, fever duration, maximum temperature, four 0–10 pain ratings, vomiting, and eight symptoms from the first three days of illness. The outcome is the recorded dengue test result.
- **Preprocessing (inside a scikit-learn `Pipeline`):** median imputation with a missingness indicator for numeric fields, most-frequent imputation and one-hot encoding for categorical fields, and standardisation for the ANN only. This gives 56 encoded inputs.
- **Grouping:** responses with identical age, gender and early-symptom answers form one group and are never split across training and test data.
- **Split:** 820 training responses (512 positive) and 198 held-out responses (118 positive).
- **Tuning:** five stratified grouped folds on the training set, positive-class F1 at threshold 0.5. Grids are listed in `analysis_plan.json`.
- **Primary model:** a multilayer perceptron with one hidden layer of 32 ReLU units, the L-BFGS solver and alpha = 1.0.
- **Nested CV:** 5 outer × 5 inner grouped folds, repeated 3 times, with tuning inside every outer training split.
- **Seed:** `20261012`, with single-threaded fitting throughout.

---

## Setup

Python 3.12 is recommended; the original run used Python 3.12.14.

```bash
git clone https://github.com/Niazul11/dengue-symptom-ml.git
cd dengue-symptom-ml
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

```bash
# 1. Main comparison on the fixed split (about 1 minute)
python run.py
python verify.py

# 2. Nested CV for all predictor sets (slow: about 5–20 min per set on two cores)
python analysis/nested.py full
python analysis/nested.py no_outcome_aware            # S1
python analysis/nested.py no_outcome_aware_no_pain    # S2
python analysis/nested.py context_only                # S3
python analysis/evaluate.py

# 3. Participant table, SHAP and extra numbers (need models/ from step 1) and figures
python analysis/table1.py
python analysis/shap_ann.py
python analysis/extra.py
python analysis/make_figures.py
```

`run.py` overwrites the files in `results/` and `models/`. The analysis scripts write to `results/additional/` and `figures/`.

Kernel SHAP uses random sampling, so a rerun gives slightly different SHAP values from those stored in `results/additional/`. The top-ranked predictors stay the same.

---

## Limitations

These are internal-validation results from a single hospital setting. The held-out set was used during earlier development of the project, so it is not a fully untouched test set. Several predictors (fever duration, maximum temperature, pain ratings) describe the whole illness and were recalled after diagnosis; the S1–S3 analyses, which are exploratory and not part of `analysis_plan.json`, show how strongly the scores depend on them. Positive and negative participants came from different care settings. The ANN probabilities are overconfident (`results/additional/extra_calibration.csv`). Test assays and testing days were not recorded. External and prospective validation is needed before any clinical use.

---

## Citation

If you use this code, please cite the dataset (above) and the article:

```bibtex
@article{hasan2026dengue,
  author  = {Hasan, Abir and Naim, Md. Niazul Islam and Islam, Md. Moinul and Haque, Aminul},
  title   = {Symptom-based early detection of dengue infection using machine learning in {Bangladesh}},
  year    = {2026},
  note    = {Submitted}
}

@misc{naim2026dataset,
  author       = {Naim, Md. Niazul Islam and Hasan, Abir},
  title        = {Early detection of dengue infection using machine learning: A survey dataset from {Bangladesh}},
  howpublished = {Mendeley Data, V1},
  year         = {2026},
  doi          = {10.17632/t2h5528tc4.1}
}
```

## License

The code is released under the [MIT License](LICENSE). The data in `data/` remain under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as published on Mendeley Data.
