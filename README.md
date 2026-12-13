# Employee Access Decision Prediction Using Machine Learning

Reproducible Python experiments for predicting historical employee access approvals and denials. This project evaluates categorical classifiers on the Amazon Employee Access Challenge and studies the tradeoffs introduced by class imbalance, feature encoding, decision thresholds, manual review, and unfamiliar input categories.

**Repository:** [https://github.com/sn207-Sifat/Employee-Access-Decision-Prediction-Using-ML-](https://github.com/sn207-Sifat/Employee-Access-Decision-Prediction-Using-ML-)

**Paper:** [IEEE report (PDF)](report/Employee_Access_Decision_Report.pdf) | [LaTeX source](report/main.tex) | [Figures](report/figures/) | [Reference results](results/reference/)

## Research problem

Historical requests are not balanced: 30,872 approvals and 1,897 denials among 32,769 labeled examples. Predicting every request as *approved* achieves 94.21% accuracy, while identifying none of the historical denials. This repository investigates which models detect denials, how preprocessing and model selection affect errors, and when recommendations should instead be referred for review.

The predicted label is a **historical administrative decision**. The classifier does not enforce authorization policy or verify whether a decision is legally or operationally correct.

## Quick start

Python 3.11 or 3.12 is recommended. Run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_data.py --source catboost
python run.py all --data data/train.csv
python compare_results.py
```

The CatBoost-hosted dataset download does not require a Kaggle account, but network access is necessary and the external host may occasionally be unavailable. The **official Kaggle download** is documented below. On Windows, activate the environment with `.venv\Scripts\activate` instead.

The complete experiment trains multiple classifiers, performs three-fold validation-based tuning and held-out evaluations, runs unseen-category tests and SHAP, and regenerates seven report figures. Outputs are written to `results/reproduced/`; the published `results/reference/` tables are never overwritten.

## Dataset

**Source:** [Amazon.com - Employee Access Challenge (Kaggle)](https://www.kaggle.com/competitions/amazon-employee-access-challenge/data). Only its **labeled `train.csv`** is needed. The competition's unlabeled `test.csv` is not used.

To fetch the original file using authenticated Kaggle access:

```bash
python -m pip install kaggle
kaggle auth login
python download_data.py --source kaggle
```

You may instead download `train.csv` manually from the official competition page, save it to `data/train.csv`, and run:

```bash
python download_data.py --check-only
```

The downloader verifies the file's schema, 32,769 records, and exact class counts, and prints its SHA-256 checksum. **Do not commit Kaggle tokens or other account credentials.** The raw training data is intentionally excluded from Git because its redistribution terms should be respected.

## Reproduce the experiments

| Experiment | Command | Output |
|---|---|---|
| Baseline comparison and class weighting | `python run.py holdout --data data/train.csv` | `results/reproduced/holdout/` |
| Three-fold ablation, optimization, review and SHAP | `python run.py advanced --data data/train.csv` | `results/reproduced/advanced/` |
| Unseen resource, manager and role-resource tests | `python run.py generalization --data data/train.csv` | `results/reproduced/advanced/` |
| Entire evaluation and all figures | `python run.py all --data data/train.csv` | `results/reproduced/` |
| Recreate the seven paper figures without model training | `python run.py figures --reference` | `results/reproduced/figures/` |
| Compare new outputs with saved reported results | `python compare_results.py` | Terminal comparison |
| Execute automated tests (dataset not required) | `python -m pytest -q` | Test summary |

The initial comparison uses a stratified **64/16/20 holdout**. A separate analysis uses **three outer stratified folds with inner validation**, plus group-disjoint tests. These are distinct protocols; their test counts and metrics must not be pooled as one experiment. The class of interest is **denial (`ACTION=0`)**. Macro F1 averages class F1 values and must not be mistaken for denial-class F1.

## Recorded findings

These figures are from the archived notebook-derived experiment outputs in `results/reference/`, **not a new execution of the packaged source**. Re-running the models may produce small environment-dependent differences.

| Initial holdout method | Accuracy | Macro F1 | Denial recall | Denial F1 |
|---|---:|---:|---:|---:|
| Always approve | 94.22% | 0.4851 | 0.0000 | 0.0000 |
| CatBoost + frequency features | 95.27% | 0.7058 | 0.3166 | 0.4364 |
| CatBoost + frequency + weighting | 90.89% | 0.7006 | 0.6464 | 0.4508 |

In the separate three-fold optimization study, the selected model obtains **0.7410 macro F1** and **0.5095 denial F1**. With unfamiliar managers, denial recall decreases to **2.60%**. Deferring requests for review reduces errors *among those still handled automatically*; this is not a measurement of completed human-review accuracy.

![Initial holdout model comparison](report/figures/holdout_comparison.jpg)

## Code organization

```text
.
├── run.py                    # Experiment entry point
├── download_data.py          # Dataset download and integrity checks
├── compare_results.py       # Compare rerun results to archived outputs
├── requirements.txt         # Versioned Python dependencies
├── src/
│   ├── data.py               # Dataset loading and field validation
│   ├── features.py           # Leakage-aware categorical count features
│   ├── holdout.py            # Initial model comparison
│   ├── advanced.py           # Three-fold tuning and selective review
│   ├── generalization.py     # Unseen-category evaluation
│   ├── explain.py            # SHAP analysis
│   ├── metrics.py            # Class-wise evaluation metrics
│   └── plots.py              # Regenerate the seven scientific figures
├── tests/                    # Automated Python tests
├── results/reference/        # Immutable reported numerical results
├── data/                     # Dataset instructions; train.csv is ignored
├── report/
│   ├── Employee_Access_Decision_Report.pdf
│   ├── main.tex              # Complete Overleaf-compatible source
│   └── figures/              # Report figures in PDF and JPG formats
└── presentation/             # Final course presentation
```

The source code is ordinary Python; **no Jupyter notebook is required** to reproduce any experiment. All model fitting is performed from the provided entry point.

## Reproducibility and limits

- Holdout and fold-level splits use fixed seeds (`42` and `2027`); numerical-library and platform differences can still affect results.
- Test labels are not used to choose hyperparameters or classification thresholds. The validation search and outer test evaluations are separate.
- Raw categorical IDs have no numeric ordering; encodings are compared rather than assuming one encoding is universally appropriate.
- SHAP scores describe associations in a fitted model. They do not identify policy correctness or causal importance.
- The GitHub workflow runs tests without accessing competition data or requiring private credentials. Full real-data reruns require downloading the dataset.

**Questions about the method, exact configurations or result interpretation:** see the [seven-page report](report/Employee_Access_Decision_Report.pdf) and the parameterized experiment source in [`src/`](src/).
