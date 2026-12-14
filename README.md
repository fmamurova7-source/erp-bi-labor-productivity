# ERP-to-BI pipeline for labor productivity monitoring

Code for the paper "Integrating ERP Data and Business Intelligence Tools for Real-Time Labor Productivity Management in Manufacturing" (ICAIIT).

The pipeline validates team-day production records, builds features, forecasts productivity (ridge regression, random forest, gradient boosting), computes the productivity gap and raises alerts. Models are evaluated on a chronological split (first 41 days train, last 18 days test), compared with three simple forecasts and with a random 80/20 split.

## Data
`garments_worker_productivity.csv` is the public dataset "Productivity Prediction of Garment Employees" (UCI Machine Learning Repository, doi:10.24432/C51S6D), licence CC BY 4.0.

## How to run
```
pip install -r requirements.txt
python pipeline.py    # models, baselines, alerts, importance, latency -> results.json, test_predictions.csv
python stats2.py      # bootstrap intervals, equal-volume alert comparison, daily view -> daily.csv
python figs.py        # figures fig1.png ... fig4.png (needs the Liberation Serif font or edit the font name)
```
Random seed is fixed (42). Latency depends on the machine.

## Licence
Code: MIT. Data: CC BY 4.0 (original authors: A. A. Imran et al.).
