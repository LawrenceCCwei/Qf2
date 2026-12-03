# Stage 2: Walk-forward backtest

## Design

This run implements [the Stage 1 specification](../../v1.3/stage1.md) on the frozen NQ, GC, and CL files. The 2024, 2025, and 2026 models use expanding training samples, the preceding validation year, and the two years before each test year for calibration. Positions are integer contracts; orders fill at the scheduled next close only when that bar is eligible. Costs are 5 bps per side with the stated notional floor.

All strategies have the same 731 test dates (2024-01-02 through 2026-11-25). Every daily net P&L equals gross P&L minus modeled trading cost. The [daily ledger](daily_pnl.csv), [model selection and split cutoffs](model_selection.csv), and [market contributions](market_contributions.csv) provide the audit trail.

## Main results

| Strategy | Net Sharpe | Max drawdown | Annualized turnover | Cumulative net P&L |
|---|---:|---:|---:|---:|
| C | 0.859 | 13.0% | 13.74 | $231,390 |
| MLP | 1.259 | 4.9% | 12.65 | $273,575 |
| EXTRA_TREES | 1.107 | 6.6% | 10.82 | $237,532 |
| EWMA | 1.181 | 5.1% | 10.16 | $257,173 |
| CONST_MLP | 0.893 | 12.9% | 11.18 | $241,594 |
| CONST_ET | 0.853 | 13.7% | 10.72 | $230,427 |
| A | 0.416 | 11.2% | 3.34 | $112,031 |
| B | 1.227 | 6.6% | 7.53 | $333,949 |

The MLP and Extra Trees portfolios have higher observed net Sharpe than C. The six paired 20-session moving-block bootstrap intervals, adjusted across comparisons, all include zero. The evidence does not establish a net Sharpe improvement over the controls.

The [equity and drawdown curves](equity_drawdown.svg) show the three main strategies. See the [complete summary](summary.csv) for volatility, achieved risk, gross P&L, and costs; the [Sharpe comparison table](sharpe_comparisons.csv) contains the 10,000-draw intervals.

The flat chart segments in 2026 are zero-position periods caused by rounding continuous targets toward zero to whole contracts. On 2026-05-08, C targeted about 0.93 NQ, 0.46 GC, and 0.48 CL contracts; all became zero. C then had 52 consecutive zero-net-P&L dates from 2026-05-08 to 2026-07-23; the MLP had 80 from 2026-05-11 to 2026-09-02, and Extra Trees had 100 from 2026-04-10 to 2026-09-01. Prices continued to change. Inactivity affects the observed volatility and drawdown comparisons. See the [position activity table](position_activity.csv).

## Robustness

| Case | C Sharpe | MLP Sharpe | Extra Trees Sharpe |
|---|---:|---:|---:|
| trend_60_sessions | 0.218 | 0.105 | 0.108 |
| without_NQ | 1.055 | 1.063 | 0.875 |
| without_GC | 0.106 | 0.179 | 0.137 |
| without_CL | 1.392 | 1.730 | 1.681 |

The leave-one-out portfolios use the same fitted forecasts and rebuild the risk-scaled positions on the remaining markets. Removing GC markedly weakens all three main strategies in this sample. The [robustness table](robustness.csv) gives full metrics; the [cost sensitivity table](cost_sensitivity.csv) revalues the same trades at 0, 5, and 10 bps per side.

## Limits

The Yahoo continuous series are price proxies. Contract transitions, actual roll trades, roll costs, fill slippage, and intraday execution are unavailable. The 2024–2026 evaluation is retrospective. The bootstrap intervals capture sampling variation in the fixed test ledger; they do not cover data construction or execution-model uncertainty.
