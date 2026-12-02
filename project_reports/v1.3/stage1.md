# Stage 1: Problem Formulation

## Research design

### Background and motivation

Time-series momentum uses a market's own past price movement to set a trading direction. Evidence across futures markets motivates a multi-market baseline, while volatility estimation, position sizing, turnover, and trading costs can materially affect its performance ([Moskowitz, Ooi, and Pedersen](materials/mosk.pdf); [Baltas and Kosowski](materials/demystifiing-time-series-momentum-strategies.pdf)). [Lim, Zohren, and Roberts](materials/1904.04912v3%20%281%29.pdf) study neural networks that learn trading signals and position sizes; [Wood, Roberts, and Zohren](materials/2105.13727v3.pdf) examine their behavior near trend reversals. This project keeps the direction rule fixed and tests whether learned forecasts of the next holding-period move improve position sizing after costs. Forecasting absolute moves is this project's supervised modeling choice.

### Research question and scope

**Does machine-learning-based position sizing improve the out-of-sample performance of a multi-market futures trend-following strategy after transaction costs?**

The study covers Nasdaq-100 futures (NQ), gold futures (GC), and WTI crude oil futures (CL). The two learned models are a shallow multilayer perceptron (MLP) and an Extra Trees ensemble. Adding 10-year Treasury note futures (ZN) is a separate extension.

A 252-session price difference determines the direction of each position, following the time-series momentum idea. The learned models forecast the magnitude of the next holding-period price move and use that forecast to adjust position size. The three main strategies are continuous trend sizing, MLP sizing, and Extra Trees sizing. NQ-only and sign-rule portfolios test diversification and continuous sizing; a calibration-selected constant multiplier and an EWMA risk forecast test whether learning adds value beyond simpler risk controls.

### Data and execution timeline

Use the supplied daily Yahoo Finance continuous futures files ([NQ](NQ.csv), [GC](GC.csv), [CL](CL.csv)) documented in the [frozen data manifest](manifest.json). Their file hashes and row counts match the manifest.

| Market | Yahoo ticker | Frozen date range | Rows | Contract multiplier |
|---|---|---|---:|---|
| Nasdaq-100 | NQ=F | 2000-09-18 to 2026-11-25 | 6,613 | $20 per index point |
| Gold | GC=F | 2000-08-30 to 2026-11-25 | 6,586 | $100 per $1/oz |
| WTI crude oil | CL=F | 2000-08-23 to 2026-11-25 | 6,594 | $1,000 per $1/barrel |

Each CSV is comma-separated with one dated row per market session. The `date` column uses `YYYY-MM-DD`; numeric columns are `open`, `high`, `low`, `close`, `adjclose`, and `volume`. Use `close` for signals and marking, high and low for range features, and `volume` to screen decision and execution bars. The checks below are reproducible with the original Stage 1 audit script and saved output. The manifest verifies the supplied files; its separate snapshot hashes require the earlier snapshots, which are not supplied here.

| Market | Invalid OHLC bars | Zero-volume bars | Nonpositive closes | Usable first-split model rows |
|---|---:|---:|---:|---:|
| NQ | 24 | 11 | 0 | 4,605 |
| GC | 441 | 418 | 0 | 2,823 |
| CL | 7 | 13 | 1 | 4,742 |

The audit found no missing closes or duplicate dates. An OHLC bar is invalid when its high is below an open, low, or close, or its low is above one of them. The single nonpositive close is CL on 2020-04-20. Keep available closes in the return history and mark open positions at those closes. Do not make a new decision or fill an order on an invalid OHLC or zero-volume bar. A model decision also requires ten consecutive eligible bars for its average-range feature; otherwise use the baseline size. Exclude training rows whose decision, scheduled fill, or outcome bar fails these checks. The first test split still has more than 19 years of eligible model history per market.

The portfolio calendar is the union of observed dates. A missing close also blocks a scheduled fill, and an open position is marked at the last available close until a new quote arrives. Cancel an order when its scheduled close is ineligible and recalculate the target at the next eligible decision close. Continuous prices are proxies for tradable contract prices. Actual contract transitions, roll trades, and roll costs are unavailable. Calculate P&L from dollar price differences so that zero or negative CL prices remain usable.

| Time | Action |
|---|---|
| After eligible close \(t\) | Calculate features, forecast risk, and determine target positions. |
| Next scheduled close \(t+1\) | Simulate execution if the bar is eligible; otherwise cancel the order. |
| Following scheduled close \(t+2\) | Use the close for the forecast label if this bar is eligible. |

Start the test portfolio in cash and liquidate at the final common close, including the liquidation cost. Refit models at each test-year boundary without resetting open positions; suppress new entries at the final close. Evaluate all strategies on the same **731 dates from 2024-01-02 to 2026-11-25**.

### Mathematical specification

Let \(P_{i,t}\) be the observed close for market \(i\) and \(M_i\) its contract multiplier. The daily dollar change per contract is \(d_{i,t}=M_i(P_{i,t}-P_{i,t-1})\). The 252-session trend and directional signal are

\[
D_{i,t}=M_i(P_{i,t}-P_{i,t-252}),
\qquad
s_{i,t}=\operatorname{sign}(D_{i,t}).
\]

Let \(\Sigma_t\) be the 60-session covariance matrix of aligned daily dollar changes. Require at least 45 valid observations and apply a $25 floor to each market’s daily dollar standard deviation \(\sigma_{i,t}\). Define the unscaled sign and continuous positions as

\[
q^B_{i,t}=\frac{s_{i,t}}{\sigma_{i,t}},
\qquad
q^C_{i,t}=q^B_{i,t}
\left|\tanh\!\left(\frac{D_{i,t}}{\sigma_{i,t}\sqrt{252}}\right)\right|.
\]

Scale each baseline portfolio toward a **12% annualized risk target** on fixed reference capital \(K=\$1{,}000{,}000\). For a position vector \(q_t\), estimated annualized dollar risk is \(\sqrt{252\,q_t^\top\Sigma_t q_t}\). Apply any risk overlay to the scaled target, then round toward zero to whole contracts and enforce order-admission limits of **150% gross notional** and **75% per market**, both relative to \(K\). Compute admission notional from the latest available close and the same floor used for transaction costs. Record achieved risk after rounding and limits; it may differ from 12%.

| Strategy | Position rule | Purpose |
|---|---|---|
| A | NQ-only sign strategy | Compare with B to assess the effect of adding markets. |
| B | Sign strategy across NQ, GC, and CL | Compare with C to assess continuous trend sizing. |
| C | Continuous trend sizing across the three markets | Base portfolio for each risk overlay. |
| D | C with MLP-based risk sizing | Test learned sizing against C, EWMA, and its constant control. |
| E | C with Extra Trees-based risk sizing | Test learned sizing against C, EWMA, and its constant control. |

C, D, and E are the three main trading versions. A and B explain the baseline; EWMA and constant sizing are controls for D and E.

### Model features, target, and position sizing

Let \(v_{i,t}\) be the 20-session standard deviation of daily dollar changes per contract, floored at $25. Both models share the same **10 input columns**.

| Input | Definition |
|---|---|
| Recent absolute move | \(\lvert d_{i,t}\rvert/v_{i,t}\) |
| Daily range | Current dollar high–low range divided by \(v_{i,t}\) |
| Volatility ratio | 5-session dollar volatility divided by \(v_{i,t}\) |
| Three momentum features | \(M_i(P_{i,t}-P_{i,t-n})/(v_{i,t}\sqrt n)\) for \(n=21,63,252\) |
| Average range | 10-session mean dollar high–low range divided by \(v_{i,t}\) |
| Three market indicators | One-hot indicators for NQ, GC, and CL |

Fit both models on pooled market-date observations. Standardize the seven numeric features using training-window means and standard deviations; leave the three market indicators binary and reuse the training transform for validation, calibration, and test rows. Use one ReLU hidden layer and a softplus output for the MLP, fitted on squared error with Adam at learning rate 0.001. Compare hidden widths 8 and 16 and weight decays 0.0001 and 0.001. For Extra Trees, use 200 trees and compare minimum leaf sizes 5 and 20 and feature fractions 0.7 and 1.0. Set the random seed to 20261202 and select settings by validation mean absolute error. The supervised target is the **absolute dollar move of one contract over the next holding period**, normalized by the risk estimate available at decision time.

\[
y_{i,t}
=\frac{\left|M_i(P_{i,t+2}-P_{i,t+1})\right|}{v_{i,t}}.
\]

Convert predictions back to dollars and calibrate them separately by market using completed outcomes from the calibration window. Floor the raw forecast at $1, then multiply it by the ratio of median observed risk to median forecast risk. Let \(\hat r_{i,t}\) be the calibrated forecast and \(r_i\) the median observed risk. Set

\[
m_{i,t}
=\operatorname{clip}\!\left[
\sqrt{\frac{r_i}{\max(\hat r_{i,t},1)}},\,0.5,\,1.5
\right].
\]

Apply \(m_{i,t}\) to C’s risk-scaled position before order admission. The positive multiplier preserves the trend direction. Overlays can move achieved risk above or below C’s 12% target within the common notional limits; report achieved risk alongside performance. Use \(m_{i,t}=1\) when the forecast is unavailable or the calibration requirements fail. The EWMA control substitutes a 20-session exponentially weighted average of past absolute dollar moves. Select each constant control to match its corresponding ML strategy’s average gross exposure during calibration.

### Out-of-sample evaluation

For test year \(Y\), use \(Y-3\) for validation and \(Y-2\) through \(Y-1\) for calibration. Fit on expanding historical samples with at least **1,250 usable observations and more than five years per market**. Include a training or validation row only once its forecast outcome is available at the relevant cutoff. For the MLP, train for at most 200 epochs and select the epoch with lowest validation mean absolute error, stopping after 20 epochs without improvement. Select the model setting with the lowest pooled validation mean absolute error on the normalized target.

Let \(Q_{i,d}\) be the position held after close \(d\), \(\tilde P_{i,d}\) the marked close, and \(U_{i,d}\) the positive execution notional per contract. Daily net P&L is

\[
\Pi_d =
\sum_i Q_{i,d-1}M_i(\tilde P_{i,d}-\tilde P_{i,d-1})
-
c\sum_i |Q_{i,d}-Q_{i,d-1}|\,U_{i,d}.
\]

Assume **5 bps per side**, \(c=0.0005\), in the base case. This is a modeled transaction cost, not a measured fill cost. Value \(U_{i,d}\) at the greater of the absolute execution quote times the contract multiplier and the notional floor set at order time. The floor is 25% of the trailing 60-session median absolute notional, based on at least 45 observations.

Define daily net return as \(R_d=\Pi_d/K\). The primary metric is **annualized net Sharpe**, \(\sqrt{252}\,\overline R/\operatorname{sd}(R)\), when the return standard deviation is positive. Also report cumulative net P&L, annualized volatility \(\sqrt{252}\operatorname{sd}(R)\), maximum drawdown, turnover, and achieved portfolio risk. With equity \(E_d=K+\sum_{u\le d}\Pi_u\), maximum drawdown is \(\max_d[1-E_d/\max_{u\le d}E_u]\). Annualized turnover is \(252/(NK)\) times total traded notional over \(N\) test sessions. Achieved risk is the test-date mean of \(\sqrt{252\,Q_d^\top\Sigma_d Q_d}/K\). Use the same evaluation dates, execution assumptions, and cost rules for every strategy.

For each ML overlay, estimate the net Sharpe difference against C, its constant control, and EWMA. Use **10,000 paired moving-block bootstrap draws** with 20-session blocks and a Bonferroni adjustment across the six comparisons. Report the maximum-drawdown comparisons separately as exploratory results.

## Next stage: Backtest and report

Present a net performance table, equity and drawdown curves, market-level P&L contributions, and paired Sharpe intervals. Report sensitivity to **0 and 10 bps per side**, a **60-session trend signal**, and **removing one market at a time**. Show how much of the result is attributable to GC and how performance changes when the portfolio is rebuilt without it. Treat the 2024–2026 evaluation as retrospective evidence and discuss the continuous-price and execution assumptions in the limitations.
