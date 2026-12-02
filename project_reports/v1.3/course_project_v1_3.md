# Course Project v1.3: Machine Learning for Futures Trend Position Sizing

## Abstract

This study tests whether learned position sizing improves after-cost performance and risk control relative to an exponentially weighted moving average (EWMA) risk forecast. A multilayer perceptron (MLP) and Extra Trees forecast the absolute holding-period price move for Nasdaq-100 (NQ), gold (GC), and WTI crude oil (CL). The reported backtest uses simulated whole contracts and 731 shared retrospective walk-forward dates from 2024-01-02 through 2026-11-25. Relative to EWMA, the MLP's observed net Sharpe was 0.078 higher and Extra Trees' was 0.062 lower. All six Bonferroni-adjusted Sharpe difference intervals included zero. Observed maximum drawdown was 4.9% for MLP and 5.1% for EWMA. Risk-matched comparisons and tail-loss inference are proposed follow-up tests.

## 1. Research question and motivation

**With trend direction and execution rules held fixed, does a learned risk forecast improve after-cost performance and risk control relative to EWMA sizing?**

Time-series momentum uses each market's own past price movement to determine trading direction. Cross-market evidence motivates the baseline ([Moskowitz, Ooi, and Pedersen](materials/mosk.pdf)); volatility scaling, turnover, and transaction costs can materially alter the result ([Baltas and Kosowski](materials/demystifiing-time-series-momentum-strategies.pdf)). Deep momentum research motivates testing learned trading rules and their behavior near trend reversals ([Lim, Zohren, and Roberts](materials/1904.04912v3%20%281%29.pdf); [Wood, Roberts, and Zohren](materials/2105.13727v3.pdf)). This project holds the direction rule fixed. Its supervised forecast of the next holding-period absolute move is a project-specific design choice.

The three main portfolios are continuous trend sizing (C), C with MLP sizing, and C with Extra Trees sizing. A is the NQ-only sign strategy and B is the three-market sign strategy. A versus B examines diversification, and B versus C examines continuous sizing. EWMA is the main comparator for the learned forecast because it uses the same sizing map. Each learned portfolio is compared with EWMA, C, and its corresponding constant-multiplier control in the six-comparison Sharpe analysis.

## 2. Data and execution assumptions

The experiment uses daily Yahoo Finance continuous futures files for [NQ](NQ.csv), [GC](GC.csv), and [CL](CL.csv), documented in the [frozen manifest](manifest.json). The files contain `date` in `YYYY-MM-DD` format and numeric `open`, `high`, `low`, `close`, `adjclose`, and `volume` columns. The Stage 1 audit reports that the original input files match the manifest.

| Market | Dates | Rows | Dollar multiplier |
|---|---|---:|---:|
| NQ | 2000-09-18 to 2026-11-25 | 6,613 | \$20 per index point |
| GC | 2000-08-30 to 2026-11-25 | 6,586 | \$100 per \$1/oz |
| CL | 2000-08-23 to 2026-11-25 | 6,594 | \$1,000 per \$1/barrel |

The Stage 1 audit reports 24, 441, and 7 invalid OHLC bars and 11, 418, and 13 zero-volume bars for NQ, GC, and CL, respectively. It reports one nonpositive CL close on 2020-04-20 and zero missing closes or duplicate dates within the input CSVs. The first test split retained 4,605 NQ, 2,823 GC, and 4,742 CL eligible model rows. The original Stage 1 audit script and saved JSON are separate companion artifacts.

The [Stage 1 specification](stage1.md) uses the union of observed market dates as the portfolio calendar. Observed closes enter the price history and mark existing positions, including the nonpositive CL close. When a quote is missing, carry forward the last available close for marking. Dollar price differences support P&L calculations across zero. A bar with invalid OHLC or zero volume is ineligible for a decision or fill. The 10-session average range requires 10 consecutive eligible bars. Use baseline sizing when a forecast is unavailable.

1. After an eligible close $t$, calculate features and determine target positions.
2. At the next scheduled close $t+1$, execute if the bar is eligible. Cancel on a missing or ineligible bar and recompute the target at the next eligible decision close.
3. At the following scheduled close $t+2$, record the label only if the decision, fill, and outcome bars meet the eligibility rules.

Begin in cash, carry positions across annual refits, and liquidate at the last common close with modeled costs. Suppress new entries at the final close.

*Implementation audit.* Stage 1 specifies cancellation at the scheduled close. The companion script and ledger are required to verify the session index, missing-bar handling, position continuity, and label eligibility in the reported run.

## 3. Strategy and model specification

For market $i$, let $P_{i,t}$ be its close, $M_i$ the contract multiplier, and $d_{i,t}=M_i(P_{i,t}-P_{i,t-1})$ its daily dollar change per contract. The 252-session trend and sign are

$$
D_{i,t}=M_i(P_{i,t}-P_{i,t-252}),\qquad s_{i,t}=\operatorname{sign}(D_{i,t}).
$$

With $\sigma_{i,t}$ denoting the 60-session dollar-change standard deviation floored at \$25, the unscaled sign and continuous positions are

$$
q^B_{i,t}=\frac{s_{i,t}}{\sigma_{i,t}},\qquad
q^C_{i,t}=q^B_{i,t}\left|\tanh\left(\frac{D_{i,t}}{\sigma_{i,t}\sqrt{252}}\right)\right|.
$$

Portfolio A uses only NQ in $q^B$; B uses all three markets in $q^B$; C uses all three in $q^C$. Each baseline targets 12% annualized ex-ante risk on fixed reference capital $K=\$1{,}000{,}000$, using a 60-session covariance estimate with at least 45 aligned observations. Proposed positions are rounded toward zero to whole contracts. Order admission caps gross notional at 150% of $K$ and single-market notional at 75% of $K$.

The models pool market-date observations. Each uses seven numeric features and three binary market indicators for NQ, GC, and CL. The numeric inputs are the latest absolute move, latest high-low range, 5-to-20-session volatility ratio, normalized momentum over 21, 63, and 252 sessions, and the 10-session average range. Normalize the absolute move and dollar ranges by $v_{i,t}$, the 20-session standard deviation of per-contract dollar changes floored at 25 dollars. Divide each dollar momentum by $v_{i,t}\sqrt{n}$ for its horizon $n$. Standardize the seven numeric features using training-window statistics and reuse that transform for validation, calibration, and test. The target is the next holding-period absolute price move per contract, scaled by decision-time volatility:

$$
y_{i,t}=\frac{|M_i(P_{i,t+2}-P_{i,t+1})|}{v_{i,t}}.
$$

Stage 1 specifies an MLP with one ReLU hidden layer and a softplus output, trained on squared error using Adam with a learning rate of 0.001. The grid crosses widths 8 and 16 with weight decays 0.0001 and 0.001. Extra Trees uses 200 trees and crosses minimum leaf sizes 5 and 20 with feature fractions 0.7 and 1.0. Both use seed `20261202`.

Convert forecasts to dollars and floor them at one dollar before market-level calibration. Scale each floored forecast by the ratio of median observed to median floored forecast risk on completed calibration outcomes. With $r_i$ denoting the median observed absolute dollar move and $\hat{r}_{i,t}$ the calibrated dollar forecast, the multiplier is

$$
m_{i,t}=\operatorname{clip}\left(\sqrt{\frac{r_i}{\max(\hat{r}_{i,t},1)}},\,0.5,\,1.5\right).
$$

This multiplier scales C's position before rounding and order admission while preserving trend direction. Use a multiplier of 1.0 when a forecast is unavailable or market-level calibration requirements are unmet. EWMA substitutes a 20-session exponentially weighted absolute-move forecast. Each constant-multiplier control targets its corresponding learned strategy's average held gross exposure during calibration. Because whole-contract rounding and notional limits can leave a residual exposure gap, the chosen multiplier and residual held-exposure gap should be reported by fold when interpreting these controls.

## 4. Walk-forward evaluation

For test year $Y$, the reported split uses expanding training history through $Y-4$, validation in $Y-3$, and calibration in $Y-2$ and $Y-1$. Stage 1 requires at least 1,250 usable training observations and a history spanning more than five years per market. Training and validation labels must have completed by their respective cutoffs. Select model settings by pooled validation mean absolute error (MAE) on the normalized target. For MLP, allow at most 200 epochs, stop after 20 epochs without validation improvement, and select the epoch with the lowest validation MAE. The [model-selection table](stage2_results/model_selection.csv) is the audit reference. Verify per-market training eligibility and the final refit and preprocessing cutoffs for each fold.

For position $Q_{i,d}$ held after close $d$, marked close $\tilde{P}_{i,d}$, and positive execution notional $U_{i,d}$, daily net P&L is

$$
\Pi_d=\sum_i Q_{i,d-1}M_i(\tilde{P}_{i,d}-\tilde{P}_{i,d-1})
-c\sum_i|Q_{i,d}-Q_{i,d-1}|U_{i,d},\qquad c=0.0005.
$$

The base case uses 5 bps per side. Set $U_{i,d}$ to the greater of the absolute execution quote times the contract multiplier and the order-time floor. Stage 1 defines the floor as 25% of the trailing 60-session median absolute notional, based on at least 45 observations. Daily net return is $\Pi_d/K$. The primary metric is annualized net Sharpe. The reported diagnostics include maximum drawdown, annualized traded-notional turnover, cumulative net P&L, realized volatility, and achieved risk. All strategies use the same 731 test dates.

## 5. Results

| Strategy | Net Sharpe | Annualized volatility | Max drawdown | Turnover | Cumulative net P&L |
|---|---:|---:|---:|---:|---:|
| A: NQ sign | 0.416 | 9.3% | 11.2% | 3.34 | \$112,031 |
| B: three-market sign | 1.227 | 9.4% | 6.6% | 7.53 | \$333,949 |
| C: continuous trend | 0.859 | 9.3% | 13.0% | 13.74 | \$231,390 |
| C + MLP | 1.259 | 7.5% | 4.9% | 12.65 | \$273,575 |
| C + Extra Trees | 1.119 | 7.4% | 6.4% | 11.06 | \$240,557 |
| C + EWMA | 1.181 | 7.5% | 5.1% | 10.16 | \$257,173 |
| C + MLP constant | 0.893 | 9.3% | 12.9% | 11.18 | \$241,594 |
| C + Extra Trees constant | 0.853 | 9.3% | 13.7% | 10.72 | \$230,427 |

Turnover is annualized traded notional divided by $K$. The [summary table](stage2_results/summary.csv) also reports gross P&L, modeled costs, and achieved risk. The [daily ledger](stage2_results/daily_pnl.csv) records positions, market contributions, equity, drawdown, and gross/cost/net P&L on every test date. The [equity and drawdown figure](stage2_results/equity_drawdown.svg) compares the three main strategies.

Relative to EWMA, the observed net Sharpe differences calculated from the rounded summary are **+0.078 for MLP** and **-0.062 for Extra Trees**. Relative to C, they are +0.400 and +0.260. The reported inference uses 10,000 paired draws with 20-session moving blocks and Bonferroni adjustment across six comparisons. All six adjusted intervals included zero. The intervals versus C were $[-0.369, 1.348]$ for MLP and $[-0.452, 1.125]$ for Extra Trees. The [comparison table](stage2_results/sharpe_comparisons.csv) is the companion source for the exact EWMA and constant-control intervals. The backtest provides insufficient evidence of a net Sharpe advantage over EWMA.

Observed maximum drawdowns were 4.9% for MLP, 6.4% for Extra Trees, and 5.1% for EWMA. The MLP's advantage of 0.2 percentage points comes from the rounded summary. The report supplies Sharpe intervals. Paired drawdown and tail-loss inference remain open.

### Market contribution and robustness

| Main strategy | NQ net P&L | GC net P&L | CL net P&L |
|---|---:|---:|---:|
| C | -\$366 | \$321,965 | -\$90,208 |
| C + MLP | \$107,955 | \$223,749 | -\$58,128 |
| C + Extra Trees | \$69,920 | \$239,581 | -\$68,944 |

Gold was the largest positive contributor in all three portfolios. In C, gold contributed 321,965 dollars versus 231,390 dollars of net portfolio P&L because the other two markets detracted. The [market contribution table](stage2_results/market_contributions.csv) attributes the original holdings. The leave-one-out exercise rebuilds the portfolio with fewer markets and reuses the original fitted forecasts.

| Robustness case | C Sharpe | MLP Sharpe | Extra Trees Sharpe |
|---|---:|---:|---:|
| 60-session trend | 0.218 | 0.105 | 0.154 |
| Without NQ | 1.055 | 1.063 | 0.961 |
| Without GC | 0.106 | 0.179 | 0.079 |
| Without CL | 1.392 | 1.730 | 1.681 |

At 0, 5, and 10 bps per side, net Sharpe is 0.933, 0.859, and 0.785 for C; 1.342, 1.259, and 1.175 for the MLP; and 1.193, 1.119, and 1.044 for Extra Trees. The [robustness](stage2_results/robustness.csv) and [cost sensitivity](stage2_results/cost_sensitivity.csv) tables contain the full results.

## 6. Interpretation and limitations

Both learned overlays exhibited lower observed volatility and shallower drawdowns than C, though against EWMA only the MLP achieved a smaller observed maximum drawdown. Portfolio B achieved a higher observed net Sharpe than C, and removing gold reduced all three net Sharpe figures in the leave-one-out table. Because the evaluation covers a single shared test period, the gold attribution and leave-one-out checks reflect dependence on gold specifically during that window.

The Yahoo Finance continuous prices proxy tradable futures prices. The ledger does not model identified contracts and rolls, observed intraday execution, or realized slippage. The 5-bps cost is a modeling assumption. The test period is retrospective. The reported bootstrap resamples the daily strategy ledger with fitted models, continuous prices, and cost assumptions held fixed.

## 7. Proposed follow-up for risk control

- **Match estimated portfolio risk during calibration.** Simulate the whole-contract positions after rounding and order admission. Use covariance available before the modeled fill to estimate risk for held positions, then choose a scale using only calibration data to approach EWMA's mean estimated risk. Freeze the scale for the test fold and report calibration and test risk gaps. Compare realized volatility, daily 95% expected shortfall (ES95), maximum drawdown, costs, and net Sharpe over shared test dates. ES95 measures the mean loss in the worst approximately 5% of net-return days. Use the same resampled date blocks for each strategy and adjust ES95 intervals over a comparison family specified before the run.
- **Vary the multiplier bounds and smoothing separately.** Use a two-by-two design with bounds of 0.50 to 1.50 or 0.75 to 1.25, and unsmoothed or a causal five-session-span exponential smoother. Apply the same settings to EWMA and the learned models. Compare each change against the original settings and reserve any setting selection for validation data.
- **Distinguish removing gold exposure from removing gold training data.** Preserve the existing fixed-forecast leave-one-out check, and add a separate NQ/CL run that refits, selects, and calibrates models using only those two markets (alongside NQ/CL EWMA). Compare both runs over the same test dates.
- **Test a forecast aligned with downside loss.** Hold the trend-direction rule and signed position fixed at each decision when defining the next holding-period loss label. Evaluate a lower-tail return quantile (equivalently, an upper-tail loss quantile) using validation pinball loss, and compare the resulting sizing rule against EWMA after costs and calibration-period risk matching.

## 8. Reproduction and audit

Use Python 3.14 with the [tested dependencies](requirements-stage2.txt), then run all four code cells in the [v1.3 notebook](course_project_v1_3.ipynb). The notebook verifies the manifest hashes, runs the whole-contract [baseline](stage2_backtest.py), checks the ledger, and runs the [risk-control extension](stage2_risk.py). The saved outputs include the [daily ledger](stage2_results/daily_pnl.csv), [rerun summary](stage2_results/summary.csv), and [ES95 intervals](stage2_results/risk_es_intervals.csv). The code uses paired circular blocks for Sharpe inference.

The original tables above document the earlier reported experiment. Seven of eight strategies match the rerun at the displayed Sharpe and P&L precision. Extra Trees returned net Sharpe 1.107 and USD 237,532 in the rerun. The earlier report lists 1.119 and USD 240,557. The original dependency lock and archived ledger are needed to isolate the difference. The notebook records the executed results of the Section 7 experiments separately from the original tables.
