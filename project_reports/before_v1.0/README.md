# Qf2

## Current course project v1.10

- [Research plan and results](course_project_plan_v1.10.md)
- [Exploratory maximum drawdown comparisons](nq_daily_ml/course_results_v1.10/drawdown_inference.csv)
- [Python requirements for the v1.10 analysis](requirements-v1.10.txt)
- [Executed v1.9 baseline notebook](nq_daily_ml/course_project_trend_ml_v1.9.ipynb)
- [Cumulative net P&L with and without gold](nq_daily_ml/course_results_v1.9/cumulative_net_pnl_gold_exclusion.png)
- [Gold exclusion performance comparison](nq_daily_ml/course_results_v1.9/gold_exclusion_comparison.csv)
- [Baseline performance and audit tables](nq_daily_ml/course_results_v1.9)
- [Frozen NQ, GC and CL snapshot manifest](nq_daily_ml/data/course_history_v1.9/manifest.json)

To reproduce the v1.10 drawdown analysis from the existing baseline ledger, run these commands from the repository root:

```sh
python -m pip install -r requirements-v1.10.txt
python nq_daily_ml/drawdown_inference_v1_10.py
```

To rebuild the v1.9 baseline ledger, install [the original requirements](requirements-v1.9.txt) in a Python 3.14 environment, select it as the Jupyter kernel and run the v1.9 notebook from the repo root or `nq_daily_ml`. The frozen CSV snapshots are included. The notebook uses [robustness_runtime.py](nq_daily_ml/robustness_runtime.py) for batched Sharpe inference and the shorter-history fit. The gold exclusion backtest and figure are in code cell 13, immediately before Interpretation. The optional archive download script requires requests.

[Previous v1.9 plan](course_project_plan_v1.9.md) · [v1.8 plan](course_project_plan_v1.8.md) · [Archived plans](archive/plans)
