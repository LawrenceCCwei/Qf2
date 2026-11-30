# Course Project Plan and Results v1.10

## Research question and protocol

Can an MLP or Extra Trees improve position sizing in a futures trend-following strategy after modeled trading costs? The trend signal determines trade direction. The risk forecast scales the continuous trend strategy’s position. EWMA is the main reference for the incremental value of the ML forecast because it uses the same position-sizing map. The six prespecified net Sharpe comparisons with Strategy C, calibration-selected constant controls and EWMA are carried forward from the [v1.8 protocol](course_project_plan_v1.8.md).

This edition analyzes the frozen [v1.9 daily net P&L ledger](nq_daily_ml/course_results_v1.9/daily_net_pnl.csv). It uses the same strategies, fitted models, execution rules and 731 retrospective walk-forward evaluation dates (2024-01-02 through 2026-11-25). Each fit and calibration uses the data eligible at its own cutoff. The base case charges 5 bps per side in modeled transaction costs. The [v1.9 plan](course_project_plan_v1.9.md) documents the historical extension, model grid and feature implementation.

## Main results

| Strategy | Annualized net Sharpe | Annualized volatility | Maximum drawdown | Cumulative net P&L |
|---|---:|---:|---:|---:|
| C, continuous trend | 1.373 | 13.89% | 7.63% | $553,198 |
| C + EWMA | 1.435 | 11.46% | 6.88% | $476,843 |
| C + MLP | 1.438 | 11.16% | 6.20% | $465,643 |
| C + Extra Trees | 1.441 | 11.31% | 6.43% | $472,906 |

Relative to EWMA, MLP and Extra Trees increased net Sharpe by 0.003 and 0.007, respectively. Both multiplicity-adjusted intervals included zero. The sample therefore provides insufficient evidence that learned sizing improved net Sharpe beyond EWMA. Both models had lower annualized volatility and shallower observed drawdown than EWMA. Strategy C earned the largest cumulative net P&L among these four strategies.

Both constant controls selected a multiplier of 1.00 in every fold, so their test ledgers coincide with C. Their gross test exposures exceeded those of their corresponding ML overlays by 5.4–20.4 percentage points of reference capital across the folds. Interpret the reported drawdown differences alongside those exposure and volatility differences.

[Performance table](nq_daily_ml/course_results_v1.9/metrics.csv) · [Net Sharpe inference](nq_daily_ml/course_results_v1.9/inference.csv) · [Exposure audit](nq_daily_ml/course_results_v1.9/exposure_matches.csv)

## Exploratory maximum drawdown comparison

Measure the reduction as EWMA’s maximum drawdown magnitude minus the ML strategy’s maximum drawdown magnitude. A positive difference means the ML overlay had a shallower drawdown. Draw 10,000 paired moving-block samples of the daily net P&L, using identical sampled date indices for all strategies. Rebuild each sampled equity path from the USD 1 million reference capital and recompute its peak-to-trough drawdown. Use a 20-session reference block and repeat with 10 and 40 sessions. For each block length, use two-sided Bonferroni-adjusted percentile intervals for the two model-versus-EWMA comparisons.

| Comparison | Observed reduction, percentage points | 20-session adjusted interval, percentage points |
|---|---:|---:|
| MLP vs. EWMA | +0.678 | [−1.295, +1.497] |
| Extra Trees vs. EWMA | +0.449 | [−0.665, +1.155] |

Both intervals include zero at all three block lengths. Each ML strategy had a shallower drawdown on the observed path. Across the resampled paths, the direction of the difference remains uncertain. These exploratory intervals are conditional on the frozen strategy ledgers and do not include model refitting.

[Drawdown results](nq_daily_ml/course_results_v1.10/drawdown_inference.csv) · [Reproduction script](nq_daily_ml/drawdown_inference_v1_10.py)

## Training history and limitations

The v1.9 extended-history experiment reran validation selection and calibration within each training-history scope. The MLP pipeline’s net Sharpe rose from 1.350 to 1.438, while Extra Trees moved from 1.444 to 1.441. These differences describe the behavior of the complete pipelines when earlier samples are available. A follow-up with identical prespecified hyperparameters in both training scopes and a paired Sharpe interval would test whether the observed MLP improvement persists under that restriction.

The evaluation is retrospective. Prices are continuous futures proxies and trading dates use the observed-date fallback. Actual contract rolls, execution prices and roll costs are not identified. Polars feature parity and timing remain implementation checks documented in v1.9.

[Training-history comparison](nq_daily_ml/course_results_v1.9/training_history_comparison.csv) · [Run configuration](nq_daily_ml/course_results_v1.9/run_config.json) · [Implementation timing](nq_daily_ml/course_results_v1.9/benchmark.csv)
