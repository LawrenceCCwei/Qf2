# Qf2

## 量化金融期末專題｜Can Machine Learning Reduce Tail Risk in Futures Trend Following?

[期末簡報（PowerPoint，18 頁）](trading_signal/v1.8.8/presentation/Qf2_v1.8.8_研究簡報.pptx) · [中文研究報告](trading_signal/v1.8.8/course_report_v1_8_8.md) · [績效總表](trading_signal/v1.8.8/results/summary.csv) · [重現步驟](#reproduce)

## 後續探索研究（v1.8.9 至 v1.9.6）

在儲存庫根目錄執行 `python trading_signal/verify_published.py` 可離線核對 v1.9.2–v1.9.6 已發佈的結果。完整重播另需[行情來源](trading_signal/v1.9.4/data/sources.csv)及 [v1.9.4 清單](trading_signal/v1.9.4/results/audit.json)所列相同快照。請自行取得有使用權的檔案，現行下載結果可能不同。未附原始行情、批次暫存或本機環境。v1.9.6 的 delivery.json 與 verification.json 保留原執行紀錄，公開版 checkpoint 已移除本機路徑。v1.9.2 的 run_manifest 記錄原始工作區，舊版換行、v1.8.8 說明文件及未在本輪呼叫的 v1.8 paired_inference 選用參數與遠端有差異。v1.9.6 的 RUNBOOK 的 verify.py、delivery.py 指令限原始工作目錄。

| 版本 | 研究問題 | 結果 |
|---|---|---|
| [v1.9.6](trading_signal/v1.9.6/README.md) | 金額誤差如何改變交易？ | 61 個警報分歧有 50 個改變成交。40,000 次選參與 6,700 條事後重播未支持更換基準。 |
| [v1.9.5](trading_signal/v1.9.5/README.md) | 降低正則化能否改善績效？ | 歷史段配對年選出的 α＝0.01 在評估期未改善 ES95 或 Sharpe。 |
| [v1.9.4](trading_signal/v1.9.4/README.md) | 換成微型合約報價後，損失金額模型是否有效？ | Amount4 未穩定勝過波動率基準，MCL 僅有 117 個共同交易日。 |
| [v1.9.3](trading_signal/v1.9.3/README.md) | 交易單位與持倉資訊各有何影響？ | 分開估計整數口數與模型效果，保留四欄作比較。 |
| [v1.9.2](trading_signal/v1.9.2/README.md) | 首單位 ΔES 能否改善加碼判斷？ | 兩期未出現穩定優勢，未採用擴充模型。 |
| [v1.9.1](trading_signal/v1.9.1/README.md) | 持倉資訊與高波動預警能否降低尾部損失？ | 2020–2023 與 2024–2026 各測試 21 組策略。預先指定的聯合預警未穩定改善績效，擴充持倉特徵的結果仍待驗證。 |
| [v1.9.0](trading_signal/v1.9.0/README.md) | 立即加倉與等待一天的價值有何差異？ | 固定時間切分比較 18 組策略，每日依機率調倉增加成本。 |
| [v1.8.9](trading_signal/v1.8.9/README.md) | 機率能否辨識有利的進場機會？ | 比較 1、5、10、20 日預測，並分解各年與各市場的損益。 |

歷史重播只採用當時可得的資料估計模型。這些期間已參與研究設計，尚需新資料獨立驗證。上方期末報告和簡報維持 v1.8.8。

## Trading signal experiment (v1.8.8-r2)

The 252-session trend sets direction, a dollar Q95 budget caps contracts, and a calibrated classifier decides whether to open or add to a position. Risk reductions remain mandatory.

Across 731 previously studied sessions, the ML strategy achieved a net Sharpe of 1.240 and daily ES95 of 0.876%, compared with 0.725 and 1.015% for 63-session momentum confirmation. Estimated annualized portfolio risk differed (3.94% versus 4.73%). Both paired 95% intervals for the differences included zero. These exploratory results do not establish a timing advantage at comparable risk.

- [Signal specification](trading_signal/qf2_v1_8_8_trading_signal_proposal_r2.md)
- [Backtest report and calibration plot](trading_signal/v1.8.8/README.md)
- [Course research report](trading_signal/v1.8.8/course_report_v1_8_8.md) and [editable presentation](trading_signal/v1.8.8/presentation/Qf2_v1.8.8_研究簡報.pptx)
- [Yearly diagnostics](trading_signal/v1.8.8/results/annual_diagnostics.csv), [market contributions](trading_signal/v1.8.8/results/market_contributions.csv), and [entry opportunities](trading_signal/v1.8.8/results/entry_opportunities.csv)
- [Code](trading_signal/v1.8.8/signal_backtest.py) and [results](trading_signal/v1.8.8/results)

## Q95 feature and model comparison (v1.8.6)

This project tests whether forecasts of the 95th percentile of single-contract downside loss can reduce after-cost tail losses in a daily futures trend strategy. The 252-session signal sets direction. Risk forecasts adjust contract counts for Nasdaq-100, gold, and WTI crude oil.

v1.8.6 tests a 63-session trend efficiency feature and linear quantile regression separately against the original 11-feature Q95 tree. In the three-market 10% risk-cap scenario, net ES95 was 0.883% for the original tree, 0.910% with trend efficiency, and 0.831% for the linear model. The revised ES95 averages exactly the worst 5% of observations with fractional weight at the cutoff. Maximum drawdown was 6.48% for the linear model and 5.46% for the original tree. All six adjusted ES95 difference intervals included zero. The tests reuse the 731 evaluation dates, and the original tree remains the primary specification.

- [Research report](project_reports/v1.8.6/course_project_v1_8_6.md)
- [Experiment code](project_reports/v1.8.6/separate_q95_experiment.py)
- [Portfolio summary](project_reports/v1.8.6/results/summary.csv), [paired ES95 inference](project_reports/v1.8.6/results/es95_inference.csv), and [results and audits](project_reports/v1.8.6/results)

## Original Q95 comparison (v1.7.2)

Compare machine-learning and rolling historical forecasts of the same downside loss in the whole-contract futures simulator. The primary, already studied 731-date sample had ES95 of 0.887% for ML Q95 and 0.993% for historical Q95. The paired 95% interval for their difference was [-0.194, -0.034] percentage points. The adjusted secondary comparison against EWMA remains inconclusive.

- [Executed notebook](project_reports/v1.7.2/course_project_ml_v1_7_2.ipynb) and [reviewed protocol](project_reports/v1.7.2/course_project_ml_v1_7_2.md)
- [Forecast scores](project_reports/v1.7.2/results/forecast_scores.csv), [portfolio summary](project_reports/v1.7.2/results/summary.csv), and [ES95 inference](project_reports/v1.7.2/results/es95_inference.csv)
- [Full ledger and audit outputs](project_reports/v1.7.2/results) and [experiment implementation](project_reports/v1.7.2/downside_experiment.py)

## Research versions

| Version | Contents |
| --- | --- |
| [v1.8.8-r2](trading_signal/v1.8.8) | Probability-based entry filter and execution audit |
| [v1.8.6](project_reports/v1.8.6) | Independent trend efficiency and linear Q95 experiments |
| [v1.8.5](project_reports/v1.8.5) | Adverse variance share and short-term adverse move tests |
| [v1.8.4](project_reports/v1.8.4) | GARCH relative volatility feature experiment |
| [v1.8.3](project_reports/v1.8.3) | MLP Q95 architecture comparison |
| [v1.8.2](project_reports/v1.8.2) | Reconciled GARCH specification and tail attribution report |
| [v1.8](project_reports/v1.8) | GARCH Q95 benchmark and tail loss attribution |
| [v1.7.2](project_reports/v1.7.2) | Executed downside-quantile experiment, exposure matching, and order-to-fill audit |
| [v1.7](project_reports/v1.7/course_project_ml_improvement_v1_7.md) | The earlier proposal |
| [v1.6](project_reports/v1.6) | [Report](project_reports/v1.6/course_project_v1_6.md), [executed notebook](project_reports/v1.6/course_project_v1_6.ipynb), [EWMA/MLP blend results](project_reports/v1.6/stage2_results/hybrid_risk_summary.csv), [risk-cap sensitivity](project_reports/v1.6/stage2_results/portfolio_risk_cap_summary.csv), and [Extra Trees environment reproduction](project_reports/v1.6/extra_trees_reproduction.py) |
| [v1.3](project_reports/v1.3) | [Stage 1 specification](project_reports/v1.3/stage1.md), [assignment outline](project_reports/v1.3/outline.md), [original Stage 2 notebook](project_reports/v1.3/course_project_v1_3.ipynb), shared code, frozen data, and [research papers](project_reports/v1.3/materials) |
| [Earlier Qf2](project_reports/before_v1.0/README.md) | Archived plans, v1.9 notebook, and v1.10 drawdown analysis |

## Reproduce

Use Python 3.14 with the [tested dependencies](project_reports/v1.3/requirements-stage2.txt). Select that environment as the Jupyter kernel. Open the desired notebook from the repository root or its version directory and run all cells. Each notebook writes to its own results directory. The new versions share the [frozen inputs](project_reports/v1.3/manifest.json) and Stage 2 implementation in v1.3.

```sh
python -m pip install -r project_reports/v1.3/requirements-stage2.txt
python project_reports/v1.8.6/separate_q95_experiment.py
python trading_signal/v1.8.8/signal_backtest.py
python trading_signal/v1.8.8/diagnostics.py
python trading_signal/v1.8.9/study.py
python trading_signal/v1.8.9/placebo.py
python trading_signal/v1.9.0/research.py
python trading_signal/v1.9.1/study.py
```
