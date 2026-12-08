# Qf2 v1.8.2 GARCH Q95 Benchmark and Tail Risk Attribution

This revision reconciles the supplied v1.8.1 specification with the executed [v1.8 experiment](../v1.8/garch_q95_experiment.py) and its [frozen results](../v1.8/results/summary.csv). The dataset, model settings, and saved backtest are those of v1.8. The analysis uses Nasdaq-100, gold, and WTI crude oil continuous futures, a 252-session trend signal, whole contracts, notional limits, and 5 bps per side. v1.8 reran the three v1.7.2 strategies and added GARCH Q95 and per-market attribution of net tail losses. The evaluated cap is an estimated annualized volatility cap.

## Model lineage

| Version | Learned model | Forecast target |
| --- | --- | --- |
| v1.6 main backtest | Small MLP and Extra Trees | Scaled absolute single-contract holding-period dollar move. The MLP trained with squared error and selected checkpoints and settings by validation MAE. |
| v1.6 downside diagnostic and v1.7 design | Histogram gradient-boosted trees | The 95th percentile of the scaled single-contract loss along the trend direction, selected by validation pinball loss. |
| v1.7.2 and v1.8 main backtest | Histogram gradient-boosted trees, labeled **ML Q95** | The same direction-conditioned loss quantile. v1.7.2 makes the rolling Historical Q95 a same-label control. v1.8 adds the GARCH Q95 benchmark. |

The older MLP remains in [the Stage 2 backtest](../v1.3/stage2_backtest.py) and the [v1.6 report](../v1.6/course_project_v1_6.md). The [v1.7 design](../v1.7/course_project_ml_improvement_v1_7.md) carries forward the gradient-boosted model from the [earlier downside diagnostic](../v1.3/stage2_risk.py). The research question shifted from predicting move magnitude to predicting an adverse tail quantile. To evaluate the network architecture directly, a future **MLP Q95** would use a linear output and train with 95% pinball loss on the same signed loss, features, and completed labels as the tree model. Its architecture and validation rule would be frozen in advance and compared on the same calibration, risk-matching, and execution protocol with independent test dates.

## 1. GARCH Q95 Model and Calibration Specifications

### 1.1 Data Processing and Estimation Setup

* **Return Definition**: For each market, single-contract dollar price changes are computed from observed continuous futures closes as $x_t = M(P_t - P_{t-1})$, where $M$ is the contract multiplier. Here the previous price is the most recent observed close in that market. GARCH updates only on finite observed changes. A finite close may update the state even when its bar fails a separate OHLC or volume check for execution. The simulator and shared scoring masks enforce those bar requirements.

* **Model Specification**: A zero-mean $\text{GARCH}(1,1)$ model is estimated via Gaussian quasi-likelihood subject to $\omega > 0$, $\alpha, \beta \ge 0$, and $\alpha + \beta \le 0.999$. Optimization uses three fixed starting points, selecting the converged solution with the lowest training objective value.

* **Sample and Numerical Stability**: For each test year $Y$, the training sample consists of observed market price changes through the end of year $Y-4$, with a minimum requirement of 1,250 observations. Price changes are divided by their training standard deviation before fitting. The initial conditional variance is the mean of the first 20 squared scaled changes, floored at $10^{-8}$. Those 20 observations are excluded when estimating the empirical standardized-residual tails. Model coefficients, the training scale, and the residual quantiles are fixed within each fold. The variance state updates with each observed close.

### 1.2 Two-Step Conditional Variance Forecast and Quantile Approximation

At decision close $t$, the recursion uses the observed day-$t$ move to calculate $h_{t+1\mid t}$. It then projects the variance of the single move ending two market observations ahead. This matches the intended holding-period change from $t+1$ to $t+2$ when both scheduled closes are observed and eligible.

$$
h_{t+2\mid t} = \omega + (\alpha + \beta) h_{t+1\mid t}
$$

Let $s_{i,t}\in\{-1,+1\}$ denote the trend direction, $z_i$ the standardized training innovations, $a_i$ the training standard deviation in dollars, and $v_{i,t}$ the decision-time 20-session dollar volatility with a $\$25$ floor. The model produces the following raw quantile on the loss-label scale.

$$
\widehat Q^{\mathrm{raw}}_{i,t}=q_{0.95}(-s_{i,t}z_i)\,
\frac{a_i\sqrt{h_{t+2\mid t}}}{v_{i,t}}.
$$

This applies an empirical innovation tail to the square root of the expected two-step variance. It approximates the two-step conditional quantile. The forecast uses observed information up through $t$; the next two bars are used later to determine whether a realized label can be scored.

### 1.3 Calibration, Fallback, and Risk Matching

* **Additive calibration.** The 95th percentile of actual minus predicted standardized loss is added to the forecast using completed labels from year $Y-2$. Each market requires at least 60 shared calibration rows. The three Q95 strategies share the dollar reference $R_i$, the empirical 95th percentile of realized single-contract dollar losses on those rows, floored at USD 1. The sizing rule divides $R_i$ by the calibrated dollar forecast floored at USD 1, takes the square root, and clips the multiplier to 0.50–1.50 before applying the yearly risk-match multiplier.

* **Fallback Mechanism**: GARCH Q95 outputs forecasts only on dates where both existing Q95 strategies are available; otherwise, it falls back synchronously to EWMA.

* **Risk Matching**: In year $Y-1$, a multiplier is selected from the existing $[0.65, 1.50]$ grid (step size $0.05$) to minimize the difference from EWMA in the calibration mean estimated risk of actual post-fill integer positions. The estimate uses the pre-fill covariance and fixed $1 million capital, with 252-session annualization. The multiplier is frozen for the test year, and test risk differences are reported separately. The simulator reruns Historical Q95, ML Q95, and EWMA under their original specifications.

## 2. Evaluation Framework and Tail Risk Attribution

* **Backtest Scenarios and Metrics**: Three scenarios are evaluated—(1) NQ/GC/CL + 10% cap (primary scenario), (2) all three markets with no additional cap, and (3) NQ/CL + 10% cap. All strategies use the same 731 evaluation dates from 2024-01-02 to 2026-11-25. The 10% cap applies to estimated annualized portfolio volatility at order formation. Commonly scorable market-days are evaluated via pinball loss and exceedance rate; portfolio-level performance is measured by ES95, maximum drawdown, net Sharpe ratio, net PnL, transaction costs, and average estimated position risk.

* **Statistical Inference**: Two ES95 differences are pre-specified per scenario ("ML minus GARCH" and "GARCH minus Historical"), totaling six exploratory comparisons. Using same-day pairing, 20-day circular blocks, and 10,000 bootstrap resamples, we report individual 95% confidence intervals, Bonferroni simultaneous intervals across the six comparisons, and Holm-adjusted $p$-values. Original v1.7.2 comparisons are retained separately. Inference resamples daily PnL pairs from the existing strategy paths and treats the fitted models and configuration as given. The resulting intervals quantify uncertainty in the ES95 differences for these paths.

* **Dual Tail Attribution Definitions**:

  1. **Strategy-Specific Worst Days**: For each strategy's own $\lfloor 0.05 \times 731\rfloor = 36$ worst net-PnL days, daily per-market gross PnL minus transaction costs is negated and averaged. Summing across markets (in dollars or percentage points) equals the strategy's tail loss.

  2. **Common Stress Days**: Fixing the 36 worst days of Historical Q95 in each scenario, per-market contributions are recomputed for all strategies on that exact date set. This diagnostic evaluates how strategies perform on the historical benchmark's stress days; because date selection is conditioned on the historical benchmark, it is treated as a descriptive comparison.

* **Out-of-Sample Statement**: Test years do not participate in model estimation, calibration, or multiplier selection. However, because these 731 trading days have already been used for prior strategy development and comparisons, the v1.8 series results are exploratory. Independent validation requires freezing all rules and evaluating on a new data period.

## 3. Persistence Cap Sensitivity Analysis

Under the primary specification, all nine "market $\times$ test fold" estimates hit the $\alpha + \beta = 0.999$ boundary cap. To examine this boundary effect, two additional persistence caps—$0.995$ and $0.9995$—were tested after inspecting the primary results. Only the persistence constraint during estimation is modified; re-estimation, forecast calibration, and integer-contract risk matching follow the exact same pipeline. ES95 differences for these two settings are reported as point estimates only and treated as exploratory diagnostics. Formal inference for the six pre-specified comparisons remains anchored to $0.999$.

## 4. Primary Scenario Results (NQ/GC/CL + 10% Cap)

| Strategy | ES95 | Max Drawdown | Net Sharpe | Net PnL (USD) | Avg. Est. Position Risk |
| :--- | :---: | :---: | :---: | :---: | :---: |
| EWMA | 1.051% | 6.65% | 1.061 | \$216,218 | 5.438% |
| Historical Q95 | 0.993% | 7.50% | 0.952 | \$185,898 | 5.106% |
| ML Q95 | 0.887% | 5.46% | 1.162 | \$213,509 | 4.946% |
| GARCH Q95 | 0.889% | 4.95% | 0.963 | \$168,317 | 4.548% |

### 4.1 Strategy Performance and Forecast Accuracy

* **ES95 Difference**: The ES95 difference for ML relative to GARCH is $-0.0025$ percentage points, with an individual 95% confidence interval of $[-0.0789, +0.0708]$ and a six-comparison Bonferroni simultaneous interval of $[-0.1039, +0.0981]$. All six GARCH-related simultaneous ES95 intervals contain zero. The original ML vs. Historical Q95 comparison in the primary scenario is fully reproduced.

* **Risk-return and residual exposure.** ML has higher observed net Sharpe and net PnL. GARCH has a lower observed maximum drawdown and a lower test mean estimated position risk, 4.548% versus 4.946% for ML. The ML minus GARCH risk gap is +0.398 percentage points over all 731 days and +1.439 points in the 2025 fold. The ES95 interval allows differences in both directions. Interpret this as an exploratory comparison of strategy paths with unequal test exposure. An equivalence claim would require a prespecified margin and a dedicated test.

* **Quantile Forecast Accuracy**: Across the 1,989 commonly scorable observations, pinball loss improves monotonically from Historical Q95 ($0.1451$) to GARCH Q95 ($0.1410$) to ML Q95 ($0.1373$).

### 4.2 Persistence Sensitivity Findings

* Lowering the persistence cap to $0.995$ reduces primary-scenario GARCH ES95 to $0.871\%$, below ML's $0.887\%$ as a point estimate.

* Raising the cap to $0.9995$ leaves GARCH ES95 unchanged at $0.889\%$ (rounded to three decimal places).

* Across all three persistence caps, GARCH maintains a lower average estimated position risk than ML in the primary scenario. These results indicate that the point-estimate ES95 ranking between ML and GARCH is sensitive to the persistence boundary constraint.

### 4.3 Historical Benchmark Stress-Day Attribution

On the 36 worst days of Historical Q95, average daily losses are $\$9,931$ for Historical Q95, $\$8,049$ for ML Q95, and $\$7,358$ for GARCH Q95. On this same date set, average daily NQ losses for ML and GARCH are approximately $\$1,480$ to $\$1,487$, substantially lower than Historical Q95's $\$2,938$. *(Note: Dates here are selected by the historical benchmark; each strategy's standalone ES95 is still computed on its own 36 worst days.)*

## 5. Execution and Output Files

Open the [executed v1.8.2 notebook](course_project_v1_8_2.ipynb) with the existing `nq-daily-research` kernel to review the frozen outputs. Setting `RERUN = True` calls the [v1.8 implementation](../v1.8/garch_q95_experiment.py) and stores the rerun under this notebook's `results/` directory. To run the original script directly, pass `--output` to choose a separate destination. The files below refer to the [v1.8 results](../v1.8/results/).

* `summary.csv`, `ledger.csv`, `risk_audit.csv`: Backtest performance summary, daily position ledger, and risk-matching audit.

* `forecasts.csv`, `forecast_scores.csv`, `garch_fit_audit.csv`: Quantile forecasts, common-sample forecast scores, estimated model parameters, and time-split logs.

* `baseline_es95_inference.csv`, `garch_es95_inference.csv`: Bootstrap inference intervals for the original baseline comparisons and the new GARCH comparisons.

* `tail_attribution.csv`, `tail_dates.csv`: Results for both tail attribution definitions and their corresponding date lists.

* `garch_persistence_sensitivity.csv`, `garch_persistence_fit_audit.csv`: Performance metrics and estimated parameters for the two additional persistence cap settings.

## References

* NTHU Quantitative Finance course notes, QF-4.5.5 GARCH(1,1)

* NTHU Quantitative Finance course notes, QF-6.5.2 Euler Decomposition

* [Bollerslev (1986)](https://public.econ.duke.edu/~boller/Published_Papers/joe_86.pdf)
