# Machine learning-based labor productivity monitoring using ERP-type data

Code for the paper "Machine Learning-Based Labor Productivity Monitoring Using ERP-Type Data: A Chronological Evaluation" (ICAIIT 2026).

The pipeline validates team-day production records, builds features, forecasts productivity (ridge regression, random forest, gradient boosting), computes the productivity gap and raises alerts. Everything is evaluated chronologically (first 41 days train, last 18 days test), for four input sets:

- S0c: conservative start of shift (department, team, target, SMV, headcount, weekday, part of month)

- S0: S0c + WIP and style changes (assumed planned)
- S1: S0 + overtime and incentive
- S2: S1 + idle time and idle workers

Clipping bounds and scaling are refitted inside every training fold. The model family and hyperparameters are chosen by rolling-origin validation on the training days only (4 windows). Alert thresholds are fixed on out-of-fold training forecasts. Uncertainty comes from a moving-block bootstrap over days (blocks of 3 days, 2,000 resamples, seed 7). Random seed of the models: 42.

## Data
`garments_worker_productivity.csv` is the public dataset "Productivity Prediction of Garment Employees" (UCI Machine Learning Repository, doi:10.24432/C51S6D), licence CC BY 4.0.

## How to run
```
pip install -r requirements.txt
sh run_all.sh
```
Files: `common.py` (data, features, forecaster, folds), `stage1.py`, `stage2a.py`, `stage2b.py`, `stage3.py`, `make_figures.py`. The `*.json` files in this repository are the outputs used in the paper. Latency depends on the machine (paper: one Intel Xeon core, 2.10 GHz, 4 GB, Python 3.12.3, scikit-learn 1.9.1, pandas 3.0.6, NumPy 2.5.4).

## Licence
Code: MIT. Data: CC BY 4.0 (original authors: A. A. Imran et al.).
