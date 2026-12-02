# Course Project Plan v1.9

This revision extends the [v1.8 protocol](course_project_plan_v1.8.md). The primary question remains whether learned risk sizing improves on the same trend strategy and EWMA exposure control after modeled costs. The execution ledger, the 2024–2026 scoring window and the six primary Sharpe comparisons stay fixed.

## 1. Historical coverage and quality

Extend the frozen 2010–2026 NQ, GC and CL histories by adding the earliest available daily Yahoo bars from 2000 onward. Preserve the existing daily rows and record source URLs, SHA-256 hashes and splice checks. Archive the extended dataset separately.

Audit early range features, especially in GC. Suppress high/low inputs on pre-2010 rows with zero or missing reported volume or identical high and low. Apply the existing invalid-range check across the full history. Retain close prices in the continuous proxy series. Missing range features exclude the affected model rows and do not cause price interpolation. Neither archive establishes contract identities or roll prices.

## 2. Polars and timing

Use Polars for CSV reading and rolling or exponentially weighted feature calculations. Keep the estimator, chronological fit and execution logic in scikit-learn, pandas and NumPy as appropriate. Compare numerical values and missing masks against the previous pandas feature expressions on the same input data at both information delays. Record median file-read and feature computation times separately, using identical data. Record fit and prediction times per model and fold. Report the measured scope of any speed difference.

## 3. Frozen parameter sensitivity

Freeze six settings per model family before running. The MLP varies hidden width and regularization. Extra Trees varies maximum depth and minimum leaf size. The notebook and run configuration specify the exact values. Continue to select the primary setting in each fold using only the preceding validation data and its cutoff audit.

Separately fix each individual setting for the entire walk-forward evaluation, and refit its coefficients and calibrate on eligible past data at each fold. Compare all fixed settings on the same 731 prospective-at-the-time test dates and the same ledger. Report net P&L, net Sharpe, drawdown and turnover by setting and year. Compare the Sharpe differences against EWMA with paired moving blocks and a Bonferroni adjustment over the twelve settings. Treat these setting comparisons as retrospective sensitivity evidence. Do not select the primary model using these results.

## 4. Effect of longer training

Rerun the complete validation selection and calibration for the legacy training scope, restricting fitting to eligible rows from 2011-01-03 onward after the original 2010 feature warm-up. Use the same feature definitions, candidate grid, test dates and ledger as the main run. Compare both tuned models and the controls. The comparison isolates training-row scope, with both arms sharing computed features and their rolling histories. Archive the fit counts and earliest decision dates by asset. Report where more history improves or worsens results separately from variation across the preset grid.

## Output

[Executed notebook](nq_daily_ml/course_project_trend_ml_v1.9.ipynb) · [Extended snapshot manifest](nq_daily_ml/data/course_history_v1.9/manifest.json) · [Results and timings](nq_daily_ml/course_results_v1.9)
