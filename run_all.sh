#!/bin/sh
# Reproduces all tables and figures of the paper (about 8 minutes on one CPU core).
python3 stage1.py          # tuning, test results, moving-block bootstrap, alerts -> results1.json, best_params.json, pr_curves.json, test_predictions.csv
python3 stage2a.py S2 40   # protocol comparison, end-of-shift inputs  -> protocols_S2.json
python3 stage2a.py S0 40   # protocol comparison, start-of-shift inputs -> protocols_S0.json
python3 stage2b.py         # permutation importance, latency, environment -> results2b.json
python3 stage3.py          # conservative input set S0c, thresholds and alert rates, paired F1 intervals, split sizes -> results3.json
python3 make_figures.py    # fig1.png ... fig4.png
