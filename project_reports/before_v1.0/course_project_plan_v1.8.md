# Course Project Plan v1.8

**Date:** 2026-11-30
**Working title:** *Does Learned Position Sizing Improve Multi-Asset Futures Trend Following After Modeled Trading Costs? Evidence from Continuous Futures Proxies*

## 1. Research questions

Use the futures trend-following rule in §10.4 of *151 Trading Strategies* as the reference. The trend rule supplies the long or short direction. The sizing rule determines how much exposure to take in that direction.

| Question | Primary comparison | Interpretation |
|---|---|---|
| Does the multi-market implementation improve risk-adjusted performance? | B, the NQ–CL–GC sign strategy, versus A, the NQ-only sign strategy, at a common ex-ante risk target. | Attribute the difference to the specified portfolio construction. Show standalone strategy results and correlations for context. |
| Does continuous sizing add value? | C, continuous trend-strength weighting, versus B, sign weighting, at the same ex-ante risk target. | The main comparison tests how the two rules allocate risk across markets. A separate sensitivity allows weak trends to reduce total exposure. |
| Does learned risk-based sizing improve on simple sizing rules? | D (shallow MLP) and E (Extra Trees), each versus C, its own exposure-matched constant multiplier, and a common EWMA risk overlay. | This is the primary research question. All overlays retain the trend direction and use the same risk-to-position map where applicable. |

The primary metric is annualized net Sharpe from the continuous-series proxy ledger after modeled trading costs. Report dollar P&L, drawdown, realized volatility, exposure and turnover to show the trade-offs behind the Sharpe differences.

## 2. Literature and course framework

Follow [Hao’s report outline](materials/Hao_report%20structure.txt) and the [original project requirements](course_project.md). Document the §10.4 reference rule and the choices required to implement it at daily frequency, including the signal timing and horizon. Use Moskowitz, Ooi, and Pedersen (2012) and Kim, Tse, and Wald (2016) to discuss time-series momentum and volatility scaling. Use [Baltas and Kosowski](https://www.cmegroup.com/content/dam/cmegroup/education/files/demystifiing-time-series-momentum-strategies.pdf) for signal design, strategy-return correlations, and the distinction between rebalancing and roll costs. Lempérière et al. (2014, Figure 5 and Eq. 3) motivate a saturating response to trend strength. The choice of a single normalized trend horizon and a tanh mapping belongs to this project.

[Lim, Zohren, and Roberts](https://arxiv.org/pdf/1904.04912) motivate a shallow neural network for learned position sizing. Here the MLP forecasts the absolute dollar move over the next holding interval, and a fixed rule converts that forecast into a position multiplier. Use Gu, Kelly, and Xiu (2020) as background for comparing nonlinear model families. Use Ledoit and Wolf (2008) to motivate paired inference on Sharpe differences, and name the paired percentile moving-block bootstrap actually used here. If discussing regime diagnostics, use [Wood, Roberts, and Zohren](https://arxiv.org/abs/2105.13727) for context.

| Course notes | Application in this project |
|---|---|
| QF-5.4.5 | Distinguish a rolling futures series used for signals from the price history of an individual contract used for executable P&L. |
| QF-6.2.2 | Separate holding-period P&L from execution costs in the portfolio ledger. |
| QF-7.3.1 and QF-7.3.4 | Use a common directional signal and compare alternative allocation rules. |
| QF-4.1.2 | Motivates conditioning on information available at the decision cutoff. The median-based regime classifications in §7 are project definitions. |

Use the [v1.7 notebook](nq_daily_ml/course_project_trend_ml_v1.7.ipynb) as prior evidence. That run used the union of observed bar dates. Preserve its configuration and results when comparing protocols.

## 3. Data, trading calendar and execution

Use the three frozen, SHA-256-pinned Yahoo daily OHLC snapshots for NQ, CL and GC. The snapshots supply session dates and daily bars. Publication timestamps, actual closing fills and contract roll identifiers remain unverified. The headline run therefore uses continuous-series proxy P&L and modeled trading costs. Consider ZN only in an extended-universe run if its quote units, calendar, publication timing and rolls are documented and every required model fit still meets the data requirements. Retain a three-market comparison on the same dates for any extension.

Complete the data audit before scoring. Report usable counts and calendar spans separately for every required fit, after feature warm-up, exclusions and outcome purging.

| Market | Snapshot, SHA-256 and price fields | First and last usable dates | Missing scheduled sessions and flagged OHLC rows | Contract multiplier, calendar and roll information |
|---|---|---|---|---|
| NQ | NQ=F, daily OHLC, 4,252 rows | 2010-01-04 to 2026-11-25 | 5 range flags | USD 20 per point; scheduled calendar to verify |
| CL | CL=F, daily OHLC, 4,251 rows | 2010-01-04 to 2026-11-25 | 0 range flags | USD 1,000 per USD/barrel; scheduled calendar to verify |
| GC | GC=F, daily OHLC, 4,251 rows | 2010-01-04 to 2026-11-25 | 25 range flags | USD 100 per USD/oz; scheduled calendar to verify |

These are source-bar coverage dates, before feature warm-up, calendar alignment and label exclusions. See the [pinned hashes and source URLs](nq_daily_ml/data/course_history/manifest.json) and [v1.8 quality flags](nq_daily_ml/course_results_v1.8/bar_quality_flags.csv). Roll IDs remain unverified for all three series.

- **Trading calendar.** Freeze a versioned historical session calendar for each market, including holidays, special closes and the exchange trade-date convention. Build the portfolio grid from the union of those schedules. Verify date mapping against the frozen proxy files and audit observed dates outside the schedule. Keep closed-market dates and scheduled dates with missing quotes as distinct ledger states. If a reliable historical calendar or date mapping cannot be verified, keep the observed-date union as an explicitly labeled v1.4-style fallback. It cannot identify sessions missing from every series, so holiday and missing-session conclusions require the verified-calendar run.
- **Decision and fill.** Use a common decision cutoff after the latest scheduled close, with an explicit timezone and overnight trade-date convention. In the proxy run assume the supplied daily bar is available by its session cutoff. Create or refresh a market order only after a scheduled session for that market, even when another market also trades on intervening dates. Schedule at most one outstanding order per market for its next scheduled close. Fill or cancel it before forming the next order. If the execution quote is missing, cancel and retain the prior position. Log the original decision, intended fill and actual ledger action. In the information-delay sensitivity, make each daily bar available one additional session on its own market calendar. Recompute all decision inputs on that delayed information set and keep the same execution and mark rules.
- **Marks and data quality.** Carry the last mark through closures and missing quotes and recognize the move at the next observed mark. Flag a missing-session stale mark separately from a scheduled closure. A one-session move requires two quotes on consecutive scheduled sessions for that market. A holiday between them can still yield a one-session move. A move across a missed scheduled quote is a catch-up move and is excluded from one-session feature, volatility and covariance estimates. Fit covariance from matched portfolio-grid dates with valid moves for all active markets. If OHLC extremes fail to enclose open and close, suppress affected range features, keep finite proxy closes and log the original rows. Fix and audit missing-feature exclusions and fallbacks.
- **Futures P&L.** Compute dollar P&L from signed contracts times the contract multiplier times the price change. Dollar differences allow zero and negative CL prices. Where individual contract quotes are available and roll rules are verified, accrue the old and new contracts’ P&L on their own segments and charge both execution legs at the roll. Replacing three long CL contracts with three long contracts in the next expiry requires six contracts of turnover. The proxy ledger uses supplied continuous closes, so its modeled turnover and costs cover observed position changes. Actual roll legs and roll costs are unmeasured. Any contract-level extension must freeze the eligible roll window, require both execution quotes, and specify how positions are handled near expiry.
- **Accounting.** Use USD 1 million fixed reference capital and zero cash return. Use fractional contracts for the headline run and truncate toward zero for the integer sensitivity. Record planned-target and filled-book exposures on the same positive-notional basis, including realized cap breaches. Start the first test block in cash and score through the final verified common liquidation close. Freeze that date using calendar and quote availability only. Suppress any scheduled rebalance at that close and charge the closing trade. Log any scheduled dates after the liquidation cutoff that are left out.

## 4. Strategy definitions and risk budget

| ID | Strategy | Rule |
|---|---|---|
| A | NQ-only sign | Hold the §10.4 direction in NQ and target the common portfolio risk, subject to caps. |
| B | Multi-market sign | Apply the same directional rule per market, weight raw contracts by inverse trailing dollar volatility, and target common portfolio risk. |
| C | Multi-market continuous | Multiply B’s unscaled signed allocations by \(\lvert\tanh(z)\rvert\) per market, then target common portfolio risk. |
| D | MLP risk overlay | Multiply C’s risk-targeted contracts by per-market multipliers from the shallow MLP risk forecast. |
| E | Extra Trees risk overlay | Apply the same map to Extra Trees forecasts, using the same feature and label definitions and fitting dates as D. |

Use a main horizon of 252 sessions and a predeclared 60-session sensitivity. For C, \(z\) is the cumulative horizon dollar price change divided by trailing daily dollar volatility times the square root of the horizon. Use the reference rule for direction and \(\lvert\tanh(z)\rvert\) for magnitude. Compute changes from roll-consistent histories when available and from the frozen proxy closes for the headline run.

Estimate covariance from aligned one-session per-contract dollar moves with valid observations for all active markets. Use a 60-session lookback, require at least 45 valid observations, and apply a USD 25 daily standard-deviation floor per contract. For a raw contract vector \(q\) and daily dollar-move covariance matrix \(\Sigma\), estimate annualized portfolio dollar risk as \(\sqrt{252\,q^\top\Sigma q}\). Scale A–C independently toward the 12% annual risk target. Apply the 150% gross and 75% per-market notional caps using the order-admission rule below. Set invalid or inactive targets to zero and report achieved risk and binding caps.

**Order admission under asynchronous fills.** At each decision cutoff, value actual positions and pending targets with the same available positive-notional inputs. Reserve gross exposure equal to actual gross plus the positive increase in absolute notional for each pending order. A pending reduction releases headroom only when it fills. A cancellation releases the reservation for that order and leaves actual holdings in place. For new orders, limit each target to the per-market cap, then scale only the proposed increases in absolute notional by one common factor so their total fits the remaining gross headroom. If the existing book and reservations already use all headroom, admit only targets that do not increase absolute notional. Apply rounding after admission and reserve against the executable quantities. Reconcile fills and cancellations before admitting new orders. Report breaches arising from price moves and distinguish them from breaches of the order-admission rule.

For the weak-trend sensitivity, use the smaller of C’s and B’s pre-cap scaling factors when sizing C. Rebuild and recalibrate any overlay applied to this version of C.

Apply overlays and controls to C’s unrounded risk-targeted contracts before caps and rounding. Allow overlays to change total risk in the headline comparison. Compare planned and filled risk with the same covariance snapshot available at order formation. For an aggregate book with asynchronous legs, use a common portfolio risk snapshot known before the execution cutoff for both vectors and record its timestamp. Report any material gap between A and B’s achieved risk alongside the diversification result.

- **Calibration-matched constant controls.** Select each constant multiplier over the fixed grid [0.50, 1.50] in 0.05 increments to minimize the gross-exposure gap on the completed calibration ledger after fills, caps and rounding. Break ties with the value closest to 1, then the smaller value. Freeze it for test and report achieved gaps for every fold. Flag a test average gap above 0.05 times reference capital as a material mismatch for interpretation. In v1.4, the constant exceeded the learned overlay by up to 0.21 times capital on this measure. Report the risk-matched comparison alongside any such gap. Neither comparison establishes equivalence in realized exposure or risk.
- **EWMA control.** Use a 20-session EWMA of completed absolute one-session per-contract dollar moves, available by the decision cutoff. Use the same per-market forecast calibration, position map and fallback as D and E.
- **Risk-matched sensitivity.** Measure risk once per portfolio date after its scheduled ledger actions, using actual filled quantities, including carried positions after cancellations and rounded quantities in the integer run. For all strategies use the same latest complete full-universe covariance available strictly before the first scheduled execution close for that date. Apply the annualized dollar-risk formula above and archive the snapshot timestamp. For each overlay, rerun the completed calibration ledger over a portfolio multiplier grid from 0.65 to 1.50 inclusive in 0.01 increments. Apply each candidate before caps, order admission and rounding. Minimize the absolute difference in mean filled-book risk versus C over identical calibration dates with valid covariance snapshots. Break ties by proximity to 1 and then by the smaller multiplier. Freeze the selected multiplier for the test block. Report the selected multiplier, whether it is at a grid endpoint, observation counts, and signed calibration and test risk gaps in dollars and as a share of reference capital alongside the paired Sharpe differences.

## 5. Forecast target and sizing map

For each eligible market decision, predict the absolute gross mark-to-market dollar P&L of one long contract from its next scheduled execution close to its following scheduled close. In that market's session notation the decision at t targets execution at t+1 and a mark at t+2. Generate the schedule before checking quote availability, and require both quotes to form a label. In a contract-level run, sum signed dollar P&L across verified segments before taking the absolute value. Charge costs in the ledger. Record the portfolio decision cutoff, market decision session, scheduled fill and outcome sessions, and availability or explicitly assumed availability. Report fill coverage using scheduled order legs and label coverage using eligible market decisions, with counts and distinct denominators. A missing label does not remove trading P&L from the scoring grid.

Fit both pooled models on common OHLC features, including recent absolute dollar moves, high–low range, trailing realized volatility and normalized trend strength. Divide the dollar label by a market-specific trailing daily dollar-volatility estimate available at decision time, subject to a floor fixed on training data. Estimate preprocessing within each fit and convert model predictions back to dollars before sizing. Prespecify two settings per ML family, select by normalized validation MAE and use seed 42. Compare the two models with EWMA on common valid observations using pooled normalized MAE and per-market dollar MAE. Report coverage and fallback rates.

For each forecast model and market, use common valid completed calibration rows to compute the median observed dollar risk \(r\) and median forecast dollar risk after flooring raw forecasts at \(\epsilon=\mathrm{USD}\,1\). Rescale the floored forecast by the ratio of those medians. With the calibrated forecast \(\hat r\), use

\[
m=\operatorname{clip}\left[\left(\frac{r}{\max(\hat r,\epsilon)}\right)^{1/2},\,0.5,\,1.5\right].
\]

Set \(m=1\) if the forecast is invalid, there are fewer than 200 common calibration observations for the market, or the observed median is at or below the floor. Freeze the calibration and map for each test block and log fallback counts.

## 6. Walk-forward protocol, costs and inference

1. **Audit fold feasibility before fitting.** Candidate test blocks are 2024, 2025 and 2026 through the frozen data end. For test year Y use Y−3 for validation and Y−2 through Y−1 for calibration. Each fit, including the fit that predicts the validation year, requires more than five calendar years and at least 1,250 usable daily observations per included market after warm-up, exclusions and purging. Set the headline window to the contiguous eligible block sequence beginning at the first common eligible year. If an interior block fails, end the headline series before that gap and disclose the failure. Report any later eligible blocks as separate cash-start runs. If no block qualifies, obtain earlier history before comparing the models.
2. **Fit, validate and calibrate in order.** Use expanding training data. Select settings using validation forecasts scored only on rows whose outcome session precedes the first calibration decision cutoff and whose outcome quote was available strictly before that cutoff. Archive excluded counts by market and fold. Lock settings before the first calibration prediction. If no valid validation rows remain, flag the fold as ineligible. Refit at the start of each calibration and test year. Admit fitting and calibration observations only after their outcome quotes are available and their outcome sessions precede the relevant cutoff. For exposure and risk matching, use ledger actions and marks available by the pre-test calibration cutoff. Fit preprocessing only on eligible training rows. Hold the test model and calibration fixed through its block.
3. **Score one chronological book.** Assign decisions to blocks by cutoff and P&L to mark dates. Carry positions and pending orders across subsequent test boundaries, retaining each order’s recorded forecast and target. Score the same mark dates across all strategies and controls, including days with no trades. Label results from previously inspected 2024–2026 data retrospective. Reserve an unseen future window or forward paper-trading period for confirmation.
4. **Charge modeled costs.** Use 5 bps one way, plus 0 and 10 bps sensitivities on identical executed quantities. Use the multiplier times the greater of the absolute execution quote and the positive floor from 25% of the trailing 60 market-session median absolute quote, requiring at least 45 observations and a positive median. Freeze the floor at the order decision. Skip discretionary orders when the floor is unavailable. For mandatory liquidation use the last valid floor available before execution. If none exists, flag the affected ledger as infeasible rather than assuming a zero cost. Mark gross exposure using the latest mark and its associated available floor. Report identifiable roll costs separately when verified.
5. **Estimate paired uncertainty.** Compute annualized Sharpe from daily P&L divided by fixed reference capital using 252 sessions per year. For net Sharpe differences, use paired 20-session moving blocks on the chronological scoring grid, 10,000 draws and seed 42. Draw identical blocks of dates across all strategies. Report sample size and Bonferroni-adjusted percentile intervals for the six primary comparisons, using two-sided per-comparison confidence \(1-0.05/6\). Make a family-wise 95% claim of added value for a model only if its adjusted lower bounds exceed zero against C, its constant control and EWMA. Interpret the intervals conditional on the realized fitted policies and sample.

## 7. Results, interpretation and robustness

| Output | Contents |
|---|---|
| Performance table | A–E and all controls. Gross and net annualized Sharpe, gross and net dollar P&L, annualized net return and volatility, maximum drawdown, average gross exposure, achieved ex-ante risk, turnover and modeled costs. State units and denominators. |
| Paired differences | Six primary net Sharpe comparisons with adjusted intervals. Report accompanying changes in risk, exposure, turnover and cost. Show the risk-matched sensitivity and achieved risk gaps next to these results. |
| Equity and drawdown | Net equity and drawdown over common dates at the same starting capital. |
| Diversification | Standalone trend-strategy correlations and each market’s P&L contribution to B. |
| Forecast accuracy | Pooled normalized and per-market dollar MAE on common rows, with counts, coverage and fallbacks. |

Present the results in the order A versus B, B versus C, then D and E versus their benchmarks. If an overlay improves gross Sharpe and loses that advantage net of costs, examine incremental turnover and modeled costs. If a model beats C and its advantage over EWMA remains uncertain, describe the measured improvement relative to C and the uncertainty about incremental ML value. If MAE improves, check whether that improvement carries through to sizing and net Sharpe.

For the regime diagnostic, use eligible training data to set market-specific medians for absolute normalized 252-session trend strength and for trailing dollar volatility. Freeze thresholds within each test block and analyze the two classifications separately. Record each state at the decision that produced the filled target. Attribute gross holding P&L to the state attached to the position actually held over the marked interval. A cancellation or missing close preserves the prior position and its attribution. Attribute turnover and costs to the order that actually executes, with terminal liquidation and unknown states kept in explicit buckets. Report decision counts separately from holding-interval counts, and reconcile gross P&L, costs and net P&L across states to the portfolio ledger.

Run the 0/10 bps cost cases, 60-session trend, weak-trend scaling, integer rounding, information delay and leave-one-market-out checks. In the omission reruns, rebuild portfolio weights and refit the pooled models and controls with the reduced universe on the same headline scoring dates. The first edition’s fixed-position P&L decomposition can illustrate market contributions under the original allocation.

Report April 20–22, 2020 WTI contributions using a separate rules-only proxy ledger for the available 2017–2026 history. Apply the predeclared mask to this ledger’s Sharpe and average daily P&L with recorded positions held intact, report the number of observations, and compute equity and drawdown on the complete ledger. Discuss the limits imposed by unresolved contract identity. Use the full CL-omission rerun to assess dependence on CL during the headline sample.

The conclusion should answer the three research questions and state the scope of the evidence. Discuss continuous-series proxy pricing, unmeasured actual roll costs, fractional positions, the retrospective sample and the period reserved for confirmation. Direct portfolio-Sharpe training from the first edition remains a follow-up experiment with a matched linear-score benchmark and a fresh holdout.

## 8. Implementation order

1. Complete the data and fold audits. Freeze snapshot hashes, calendar and cutoff definitions, missing-price handling, quote fields, exact fold dates, feature windows, model settings, risk limits, cost-floor policy and seeds in a dated run configuration.
2. Build and reconcile A–C in one ledger. Verify ordinary fills, a missing scheduled close, asynchronous cap reservations, a market holiday, stale and catch-up marks, negative prices, fold transitions and terminal liquidation.
3. Fit and calibrate EWMA, MLP and Extra Trees. Verify feature and label timestamps, exposure matching and filled-book diagnostics before scoring the overlays.
4. Produce the primary tables, paired intervals, equity and drawdown charts, regime diagnostics and robustness results. Archive per-market and per-fold training spans, observation counts, missing data, stale marks, fill and label coverage, and forecast fallbacks with the results.

## Acceptance checks

- Archive the snapshot hashes, historical calendar versions or fallback designation, cutoff timezone, per-market date coverage and exact eligible folds. Include the audit table and model readiness checks with the results.
- Verify at least one scheduled closure and one synthetic missing scheduled close. Confirm that neither creates a fictitious fill, that a canceled order cannot execute later, and that labels follow the asset calendar. Check an overnight trade-date boundary and the one-session availability delay. Test validation rows whose outcomes arrive after the first calibration cutoff. Test a pending reduction on a closed or delayed market alongside an increase on another market, and verify that the increase uses only unreserved capacity.
- Reconcile daily asset P&L, execution costs and portfolio P&L, including regime buckets. Check that the model and each control use identical headline mark dates and that all six paired differences use the same bootstrap draw indices.

## v1.8 implementation decisions

- Export a preflight table for every candidate validation fit and market before training. Include the first and last eligible decision dates, last completed label, observation count, span and pass flag. If every candidate fails, publish the audit and stop the ML comparison. Do not relax either threshold.
- Use one shared order and label schedule keyed by market and scheduled fill date. Choose the last eligible prior cutoff; eligibility requires a scheduled session for the market. A closure creates no new order. A missing scheduled execution quote cancels the order and invalidates its forecast label. Look up prices explicitly at the scheduled fill and following market session, including when those dates are separated by another market's sessions.
- Under the observed-date proxy, the Chicago clocks are assumed to be 22:00 for decisions and covariance availability and 16:00 for next-session execution. Use the as-of snapshot and risk-matching protocol in §4. Record the multiplier grid and tie-breaks in the frozen run configuration.
- The [v1.8 notebook](nq_daily_ml/course_project_trend_ml_v1.8.ipynb) retains the observed-date fallback. Official historical schedules and Yahoo date mapping remain separate verification work.

## Revision history

| Version | Changes |
|---|---|
| v1.4 | Pinned the three-market proxy design, numeric risk and calibration settings, an information-delay test and a separate WTI stress ledger. |
| v1.5 | Integrated the course-note framework, data and roll-cost explanations, gross-versus-net results, conditional interpretation and regime analysis from the first edition. Added the fold feasibility audit and scheduled-session treatment for missing quotes, and gave the risk-matched comparison a place alongside the headline results. |
| v1.6 | Distinguished verified calendars from the observed-date fallback, defined order and label timing on market calendars, tightened fold feasibility and cost-floor rules, and specified ledger-reconcilable regime attribution and exposure-match interpretation. |
| v1.7 | Added validation-fit preflight and unified order and label scheduling. Set the validation outcome cutoff for model selection, reserved gross exposure for pending increases, and defined the filled-book risk multiplier grid and reporting by fold. |
| v1.8 | Implements the supplied v1.7_1 amendments in the shared trading ledger, freezes the 86-point calibration grid, and archives per-market validation cutoff counts. |
