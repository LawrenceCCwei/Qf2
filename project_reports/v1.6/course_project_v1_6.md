# Course Project v1.6: Machine Learning for Futures Trend Position Sizing

## Abstract

This study tests whether learned position sizing improves after-cost performance and risk control relative to an exponentially weighted moving average (EWMA) risk forecast. A multilayer perceptron (MLP) and Extra Trees forecast the absolute holding-period price move for Nasdaq-100 (NQ), gold (GC), and WTI crude oil (CL). The simulated whole-contract backtest shares 731 retrospective walk-forward test dates from 2024-01-02 through 2026-11-25. Relative to EWMA, the reproduced net Sharpe differences were +0.078 for MLP and -0.074 for Extra Trees. All six adjusted Sharpe intervals included zero. The exploratory risk-matched tests also found that all 24 adjusted expected-shortfall intervals included zero.

## 1. Research question and motivation

**With trend direction and execution rules held fixed, does a learned risk forecast improve after-cost performance and risk control relative to EWMA sizing?**

Time-series momentum uses each market's own past price movement to determine trading direction. Cross-market evidence motivates the baseline ([Moskowitz, Ooi, and Pedersen](../v1.3/materials/mosk.pdf)), while volatility scaling, turnover, and transaction costs can materially alter realized performance ([Baltas and Kosowski](../v1.3/materials/demystifiing-time-series-momentum-strategies.pdf)). Deep momentum research motivates testing learned trading rules and their behavior near trend reversals ([Lim, Zohren, and Roberts](../v1.3/materials/1904.04912v3%20%281%29.pdf); [Wood, Roberts, and Zohren](../v1.3/materials/2105.13727v3.pdf)). This project holds the direction rule fixed. Its supervised forecast of the next holding-period absolute move is a project-specific design choice.

The three main portfolios are continuous trend sizing (C), C with MLP sizing, and C with Extra Trees sizing. A is the NQ-only sign strategy and B is the three-market sign strategy. A versus B measures the effect of expanding the traded universe under sign sizing, including any change in risk allocation and costs. B versus C measures the effect of introducing continuous sizing on the three-market strategy under the same nominal risk target and order rules. EWMA is the primary comparator because it uses the same dynamic sizing map. Each learned overlay is compared with EWMA, C, and its own constant-multiplier control.

## 2. Data and execution assumptions

The experiment uses daily Yahoo Finance continuous futures files for [NQ](../v1.3/NQ.csv), [GC](../v1.3/GC.csv), and [CL](../v1.3/CL.csv), documented in the [frozen manifest](../v1.3/manifest.json). Each file contains `date` in `YYYY-MM-DD` format alongside numeric `open`, `high`, `low`, `close`, `adjclose`, and `volume` columns. The Stage 1 audit reports that the original input files match the manifest.

| Market | Dates | Rows | Dollar multiplier |
| ----- | ----- | ----- | ----- |
| NQ | 2000-09-18 to 2026-11-25 | 6,613 | \$20 per index point |
| GC | 2000-08-30 to 2026-11-25 | 6,586 | \$100 per $1/oz |
| CL | 2000-08-23 to 2026-11-25 | 6,594 | \$1,000 per $1/barrel |

The Stage 1 audit reports 24, 441, and 7 invalid OHLC bars and 11, 418, and 13 zero-volume bars for NQ, GC, and CL, respectively. It identifies one nonpositive CL close on 2020-04-20 and zero missing closes or duplicate dates within the input CSVs. The original audit reports 4,605 NQ, 2,823 GC, and 4,742 CL eligible rows in the first split. The rerun checks the bundled manifest hashes and enforces the per-market eligibility thresholds during training.

The [Stage 1 specification](../v1.3/stage1.md) defines the portfolio calendar as the union of observed market dates. Observed closes enter the price history and mark existing positions, including the nonpositive CL close. When a quote is missing, the last available close is carried forward for marking, and dollar price differences support P&L calculations across zero. A bar with invalid OHLC or zero volume is ineligible for a decision or fill. The 10-session average range requires 10 consecutive eligible bars, and baseline sizing is used whenever a forecast is unavailable.

1. After an eligible close $t$, the system computes features and determines target positions.

2. At the next scheduled close $t+1$, execute if the bar is eligible. Otherwise cancel the order and keep the current position. Recompute the target at the next eligible decision close.

3. At the following scheduled close $t+2$, the label is recorded only if the decision, fill, and outcome bars all meet the eligibility rules.

Each backtest begins in cash, carries positions across annual refits, suppresses new entries at the final close, and liquidates at the last common close with modeled costs.

*Implementation audit.* The supplied simulation uses successive rows of the observed-date union for $t+1$ and $t+2$ and excludes unfinished or ineligible labels before fitting. The executed notebook checks date coverage, final liquidation, net P&L, and equity reconciliation.

## 3. Strategy and model specification

For market $i$, let $P_{i,t}$ be its close, $M_i$ the contract multiplier, and $d_{i,t}=M_i(P_{i,t}-P_{i,t-1})$ its daily dollar change per contract. The 252-session trend and sign are

$$
D_{i,t}=M_i(P_{i,t}-P_{i,t-252}),\qquad s_{i,t}=\operatorname{sign}(D_{i,t}).
$$

With $\sigma_{i,t}$ denoting the 60-session dollar-change standard deviation floored at \$25, the unscaled sign and continuous positions are

$$
q^B_{i,t}=\frac{s_{i,t}}{\sigma_{i,t}},\qquad q^C_{i,t}=q^B_{i,t}\left\vert{}\tanh\left(\frac{D_{i,t}}{\sigma_{i,t}\sqrt{252}}\right)\right\vert{}.
$$

Portfolio A uses only NQ in $q^B$. B uses all three markets in $q^B$. C uses all three in $q^C$. Each baseline targets 12% annualized ex-ante risk on fixed reference capital $K=\$1{,}000{,}000$, using a 60-session covariance estimate with at least 45 aligned observations. Proposed positions are rounded toward zero to whole contracts. Order admission caps gross notional at 150% of $K$ and single-market notional at 75% of $K$.

The models pool market-date observations and share seven numeric features plus three binary market indicators (NQ, GC, and CL). The numeric inputs are the latest absolute move, latest high-low range, 5-to-20-session volatility ratio, normalized momentum over 21, 63, and 252 sessions, and the 10-session average range. The absolute move and dollar ranges are normalized by $v_{i,t}$, the 20-session standard deviation of per-contract dollar changes floored at \$25, and each dollar momentum is divided by $v_{i,t}\sqrt{n}$ for its horizon $n$. The seven numeric features are standardized using training-window statistics only, and that transform is reused for validation, calibration, and test. The target is the next holding-period absolute price move per contract, scaled by decision-time volatility:

$$
y_{i,t}=\frac{\vert{}M_i(P_{i,t+2}-P_{i,t+1})\vert{}}{v_{i,t}}.
$$

Stage 1 specifies an MLP with one ReLU hidden layer and a softplus output, trained on squared error using Adam with a learning rate of $0.001$. The hyperparameter grid crosses widths 8 and 16 with weight decays $0.0001$ and $0.001$. Extra Trees uses 200 trees and crosses minimum leaf sizes 5 and 20 with feature fractions 0.7 and 1.0. Extra Trees uses seed `20261202`. MLP seeds are derived from that base seed and the fold and candidate.

Forecasts are converted to dollars and floored at \$1 before market-level calibration. Each floored forecast is scaled by the ratio of median observed risk to median floored forecast risk on completed calibration outcomes. With $r_i$ denoting the median observed absolute dollar move and $\hat{r}_{i,t}$ the calibrated dollar forecast, the overlay multiplier is

$$
m_{i,t}=\operatorname{clip}\left(\sqrt{\frac{r_i}{\max(\hat{r}_{i,t},1)}},\,0.5,\,1.5\right).
$$

This multiplier scales C's position before rounding and order admission while preserving trend direction, defaulting to $1.0$ when a forecast is unavailable or market-level calibration requirements are unmet. EWMA substitutes a 20-session exponentially weighted absolute-move forecast. Each constant-multiplier control targets its corresponding learned strategy's average held gross exposure during calibration. Because whole-contract rounding and notional limits can leave a residual exposure gap, the chosen multiplier and residual held-exposure gap should be reported by fold when interpreting these controls.

## 4. Walk-forward evaluation

For test year $Y$, fit on expanding history through $Y-4$, validate in $Y-3$, and calibrate in $Y-2$ and $Y-1$. Each market must have at least 1,250 usable training observations spanning more than five years. Training, validation, and calibration labels must have completed by their respective cutoffs. Select settings by pooled validation mean absolute error (MAE) on the normalized target. For MLP, allow up to 200 epochs and stop after 20 without a sufficient validation improvement. Predictions use the best saved weights. The exported `epochs` field counts the epochs run. The selected model and training-window preprocessing carry forward into calibration and test for that fold. See the [model-selection table](stage2_results/model_selection.csv).

For position $Q_{i,d}$ held after close $d$, marked close $\tilde{P}_{i,d}$, and positive execution notional $U_{i,d}$, daily net P&L is

$$
\Pi_d=\sum_i Q_{i,d-1}M_i(\tilde{P}_{i,d}-\tilde{P}_{i,d-1}) -c\sum_i\vert{}Q_{i,d}-Q_{i,d-1}\vert{}U_{i,d},\qquad c=0.0005.
$$

The base case assumes 5 bps per side. Execution notional $U_{i,d}$ is the greater of the absolute execution quote times the contract multiplier and the order-time floor, which Stage 1 defines as 25% of the trailing 60-session median absolute notional (requiring at least 45 observations). Daily net return is $\Pi_d/K$. The primary performance metric is annualized net Sharpe. Supporting metrics are maximum drawdown, annualized traded-notional turnover, cumulative net P&L, realized volatility, and achieved risk across the same 731 test dates.

## 5. Reproduced results

| Strategy | Net Sharpe | Annualized volatility | Max drawdown | Annualized turnover | Net P&L (USD) |
| --- | --- | --- | --- | --- | --- |
| A: NQ sign | 0.416 | 9.3% | 11.2% | 3.34 | 112,031 |
| B: three-market sign | 1.227 | 9.4% | 6.6% | 7.53 | 333,949 |
| C: continuous trend | 0.859 | 9.3% | 13.0% | 13.74 | 231,390 |
| C + MLP | 1.259 | 7.5% | 4.9% | 12.65 | 273,575 |
| C + Extra Trees | 1.107 | 7.4% | 6.6% | 10.82 | 237,532 |
| C + EWMA | 1.181 | 7.5% | 5.1% | 10.16 | 257,173 |
| C + MLP constant | 0.893 | 9.3% | 12.9% | 11.18 | 241,594 |
| C + Extra Trees constant | 0.853 | 9.3% | 13.7% | 10.72 | 230,427 |

The tables in this version use the executed [Stage 2 notebook](course_project_v1_6.ipynb) and its [rerun summary](stage2_results/summary.csv), [daily ledger](stage2_results/daily_pnl.csv), and [cumulative net P&L chart](stage2_results/cumulative_net_pnl.png), which includes EWMA. The [EWMA diagnostics figure](stage2_results/ewma_diagnostics.png) shows market contribution and cost sensitivity. Annualized turnover is annualized traded notional divided by $K$.

Seven strategies match the earlier report at the displayed precision. Earlier Extra Trees reported Sharpe 1.119 and net P&L of USD 240,557. In this rerun the values are 1.107 and USD 237,532. The Python 3.12 reproduction below matches the earlier result at the displayed precision. All main tables below use the Python 3.14 run to keep the baseline, robustness, and risk-control results on a common environment.

| Overlay | Control | Net Sharpe difference | Adjusted interval |
| --- | --- | --- | --- |
| C + MLP | C: continuous trend | +0.400 | [-0.369, 1.348] |
| C + MLP | C + MLP constant | +0.366 | [-0.477, 1.356] |
| C + MLP | C + EWMA | +0.078 | [-0.607, 0.899] |
| C + Extra Trees | C: continuous trend | +0.248 | [-0.465, 1.103] |
| C + Extra Trees | C + Extra Trees constant | +0.253 | [-0.538, 1.182] |
| C + Extra Trees | C + EWMA | -0.074 | [-0.529, 0.413] |

The [Sharpe comparison table](stage2_results/sharpe_comparisons.csv) uses 10,000 paired circular 20-session block draws and Bonferroni adjustment across the six comparisons. Every interval includes zero. At 5 bps per side, the observed MLP drawdown is 4.9% versus 5.1% for EWMA, and the Extra Trees drawdown is 6.6%. These are observed path statistics. Paired drawdown intervals are unavailable for this whole-contract rerun.

### Market contribution and robustness

| Strategy | NQ (USD) | GC (USD) | CL (USD) |
| --- | --- | --- | --- |
| C: continuous trend | -366 | 321,965 | -90,208 |
| C + MLP | 107,955 | 223,749 | -58,128 |
| C + Extra Trees | 67,168 | 236,749 | -66,385 |
| C + EWMA | 71,441 | 238,975 | -53,243 |

Gold contributed USD 321,965 to C on total net P&L of USD 231,390. NQ and CL together accounted for the difference. The [market contribution table](stage2_results/market_contributions.csv) describes the original holdings.

| Case | C | MLP | Extra Trees | EWMA |
| --- | --- | --- | --- | --- |
| 60-session trend | 0.218 | 0.105 | 0.108 | 0.338 |
| Without NQ | 1.055 | 1.063 | 0.875 | 1.053 |
| Without GC | 0.106 | 0.179 | 0.137 | 0.283 |
| Without CL | 1.392 | 1.730 | 1.681 | 1.744 |

The [robustness run](stage2_results/robustness.csv) reuses the original fitted forecasts and full-panel covariance while changing the trend horizon or traded universe. The EWMA column was recomputed with the original fold calibration, the same case parameters, and the same execution code. Its unmodified baseline was checked against each of the 731 saved daily net P&Ls. Removing GC worsens observed net Sharpe in all columns.

| Strategy | 0 bps | 5 bps | 10 bps |
| --- | --- | --- | --- |
| B: three-market sign | 1.268 | 1.227 | 1.186 |
| C: continuous trend | 0.933 | 0.859 | 0.785 |
| C + MLP | 1.342 | 1.259 | 1.175 |
| C + Extra Trees | 1.180 | 1.107 | 1.034 |
| C + EWMA | 1.249 | 1.181 | 1.113 |

The [cost sensitivity table](stage2_results/cost_sensitivity.csv) uses the same positions at each modeled cost rate.

## 6. Interpretation and limitations

**Time-varying sizing and forecasting.** MLP, Extra Trees, and EWMA all had lower observed volatility and smaller drawdowns than C. Their constant controls had volatility near C's. This is consistent with a role for time-varying sizing. The experiment does not isolate its causal contribution because the strategies' realized exposure and risk differ. The Sharpe intervals against EWMA remain wide and include zero.

**Turnover and gross performance.** B had a higher net Sharpe than C (1.227 vs. 0.859) at similar volatility and around 45% lower realized turnover. B also led at zero modeled cost (1.268 vs. 0.933). Costs account for part of the observed Sharpe gap. The change in positions and gross returns also matters.

**Gold dependence.** Gold was the largest positive market contributor in the three-market portfolios. Both the attribution and the leave-one-out evidence are conditional on a single shared 2024 to 2026 test period. The comparison with separate NQ/CL model training appears below.

**Execution and inference.** Yahoo Finance continuous prices proxy tradable futures. The simulation uses modeled per-side costs and does not identify roll trades, intraday fills, or realized slippage. Bootstrap intervals condition on the fitted strategies and the fixed evaluation ledger.

## 7. Exploratory risk-control results

Each fold selects a whole-contract scale during calibration using preceding-date covariance and a 0.65 to 1.50 candidate grid in increments of 0.05. Apply the selected scale to the test fold. The reference is original-policy EWMA. Comparisons use same-policy EWMA. The two-by-two experiment crosses original or tighter multiplier bounds with no smoothing or a causal five-session-span exponential smoother. Bounds apply before portfolio scaling. Residual differences after matching reached 0.21 percentage points in calibration versus original-policy EWMA and 0.58 percentage points in testing versus same-policy EWMA.

| Markets | Strategy | ES95 | Max drawdown | Net Sharpe |
| --- | --- | --- | --- | --- |
| NQ/GC/CL | C + EWMA | 1.126% | 5.10% | 1.181 |
| NQ/GC/CL | C + MLP | 1.091% | 5.16% | 1.261 |
| NQ/GC/CL | C + Extra Trees | 1.121% | 6.58% | 1.107 |
| NQ/GC/CL | C + Downside Q95 | 1.092% | 5.01% | 1.234 |
| NQ/CL | C + EWMA | 1.380% | 12.67% | 0.283 |
| NQ/CL | C + MLP | 1.411% | 11.11% | 0.227 |
| NQ/CL | C + Extra Trees | 1.370% | 11.33% | 0.072 |
| NQ/CL | C + Downside Q95 | 1.394% | 11.07% | 0.127 |

The table shows the original multiplier policy after risk calibration. ES95 is the average net loss on the worst approximately 5% of days, as a percentage of reference capital. The three-market MLP minus EWMA ES95 difference was -0.035 percentage points with adjusted interval [-0.146, 0.095]. All 24 adjusted comparisons across markets, policies, and learned models included zero. The [risk summary](stage2_results/risk_control_summary.csv), [fold audit](stage2_results/risk_control_folds.csv), and [paired ES95 intervals](stage2_results/risk_es_intervals.csv) include the full grid. The downside model selects on validation pinball loss and makes a market-level residual adjustment on completed calibration outcomes. Its [forecast audit](stage2_results/downside_forecast_audit.csv) reports coverage and forecast losses separately from trading performance.

**Without gold, reusing forecasts versus refitting.** The original-policy NQ/CL refit returned net Sharpe of 0.283 for EWMA, 0.087 for MLP, and 0.072 for Extra Trees before the added calibration-risk scaling. The [NQ/CL rerun](stage2_results/no_gold_refit.csv) also estimates covariance on the two remaining markets. A comparison with the fixed-forecast exclusion therefore reflects both refitting and the covariance change.

## 8. Reproducibility and audit

Use Python 3.14 with the [tested dependencies](../v1.3/requirements-stage2.txt). Run the [executed notebook](course_project_v1_6.ipynb) from the workspace root or its v1.6 directory. The [baseline code](../v1.3/stage2_backtest.py) reads the bundled frozen data and writes the ledger. The [risk extension](../v1.3/stage2_risk.py) runs the exploratory variants. The notebook verifies 731 shared dates for eight baseline strategies, final liquidation, daily cost reconciliation, and equity continuity. The original standalone verifier and dependency lock are separate artifacts and were unavailable for this review.

To reproduce the EWMA column in Section 5 after running the baseline notebook cell, obtain the original fold weights with `bt.test_multipliers(data, yearly)`. Pass the EWMA weights and `strategies=("EWMA",)` to `bt.simulate` with the same horizon and market subsets listed in the baseline robustness cases. Compute net Sharpe with `bt.summarize`.

### Extra Trees environment reproduction

The same strategy code, frozen input files, evaluation dates, and seed returned Sharpe 1.118668 and net P&L of USD 240,557.36 under Python 3.12.12 with NumPy 2.2.6, pandas 2.2.3, and SciPy 1.15.3. This result matched across scikit-learn 1.6.1, 1.7.2, 1.8.0, and 1.9.1 with the other packages held fixed. Each fold selected 200 trees, minimum leaf size 20, and feature fraction 0.7. The corresponding validation MAEs differed from the Python 3.14 run. The Python 3.12.12 and scikit-learn 1.8.0 environment also reproduced all eight baseline strategies at the earlier report's displayed precision. The Extra Trees Sharpe difference versus EWMA was -0.062, with adjusted interval [-0.485, 0.378].

The controlled comparison below holds Python 3.12.12, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.9.1, input hashes, and seed fixed.

| pandas | Extra Trees net Sharpe | Net P&L (USD) |
| --- | ---: | ---: |
| 2.2.3 | 1.118668 | 240,557.36 |
| 3.1.1 | 1.106833 | 237,531.96 |

Changing pandas alone reproduced the full reported difference. Under the two pandas versions, 1,393 finite closing prices differed in their last floating-point digits (maximum absolute difference about 2.27e-13 in price units). Feature values and validation errors changed, but the trade eligibility masks, label eligibility masks, and selected Extra Trees hyperparameters matched. Switching SciPy and NumPy to 1.18.1 and 2.5.5 while keeping pandas 2.2.3 reproduced the 1.118668 result. The evidence identifies a pandas-dependent numerical input difference in this pipeline. It does not identify the original installation or a specific tree split.

The [reproduction script](extra_trees_reproduction.py) and [pinned dependencies](requirements-extra-trees-repro.txt) reproduce the earlier overlay result from the workspace root:

```powershell
uv run --no-project --python 3.12.12 --with-requirements project_reports/v1.6/requirements-extra-trees-repro.txt python project_reports/v1.6/extra_trees_reproduction.py
```
