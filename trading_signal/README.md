# 交易訊號研究

[代號與公式](../docs/notation.md) · [專案首頁](../README.md) · [離線驗證與重現](../docs/reproduce.md) · [早期提案](archive/README.md)

## 目前研究

機器學習（ML）組以單日損失預警（B1）限制加碼，主要對照是波動率預警（V）。只用風險預算的策略記為 Q。預警門檻 P80 和 P85 分別指同市場歷史分數的第 80 和第 85 百分位。日 ES95 衡量最差 5% 交易日的平均損失。

| 版本 | 研究問題 | 決策 |
| --- | --- | --- |
| [v1.10.0](v1.10.0/README.md) | 風險配平後，ML 是否勝過波動率預警？ | 保留固定 B1，動態配平僅作比較。 |
| [v1.9.9](v1.9.9/README.md) | 哪些策略值得常態比較？ | 保留 Q、V、B1 與 P85。 |
| [v1.9.8](v1.9.8/README.md) | 只剩一口時能否放寬預警？ | 沿用 P80，P85 待新資料複驗。 |
| [v1.9.7](v1.9.7/README.md) | 持有期間與加碼口數有何影響？ | 延長預測期間未穩定勝過 V。 |

## 早期研究紀錄

| 版本 | 研究問題 | 結果 |
|---|---|---|
| [v1.9.6](../trading_signal/v1.9.6/README.md) | 金額誤差如何改變交易？ | 61 個警報分歧有 50 個改變成交。40,000 次選參與 6,700 條事後重播未支持更換基準。 |
| [v1.9.5](../trading_signal/v1.9.5/README.md) | 降低正則化能否改善績效？ | 歷史段配對年選出的 α＝0.01 在評估期未改善 ES95 或 Sharpe。 |
| [v1.9.4](../trading_signal/v1.9.4/README.md) | 換成微型合約報價後，損失金額模型是否有效？ | Amount4 未穩定勝過波動率基準，MCL 僅有 117 個共同交易日。 |
| [v1.9.3](../trading_signal/v1.9.3/README.md) | 交易單位與持倉資訊各有何影響？ | 分開估計整數口數與模型效果，保留四欄作比較。 |
| [v1.9.2](../trading_signal/v1.9.2/README.md) | 首單位 ΔES 能否改善加碼判斷？ | 兩期未出現穩定優勢，未採用擴充模型。 |
| [v1.9.1](../trading_signal/v1.9.1/README.md) | 持倉資訊與高波動預警能否降低尾部損失？ | 2020–2023 與 2024–2026 各測試 21 組策略。預先指定的聯合預警未穩定改善績效，擴充持倉特徵的結果仍待驗證。 |
| [v1.9.0](../trading_signal/v1.9.0/README.md) | 立即加倉與等待一天的價值有何差異？ | 固定時間切分比較 18 組策略，每日依機率調倉增加成本。 |
| [v1.8.9](../trading_signal/v1.8.9/README.md) | 機率能否辨識有利的進場機會？ | 比較 1、5、10、20 日預測，並分解各年與各市場的損益。 |

歷史重播只採用當時可得的資料估計模型。這些期間已參與研究設計，尚需新資料獨立驗證。上方期末報告和簡報維持 v1.8.8。

## Trading signal experiment (v1.8.8-r2)

The 252-session trend sets direction, a dollar Q95 budget caps contracts, and a calibrated classifier decides whether to open or add to a position. Risk reductions remain mandatory.

Across 731 previously studied sessions, the ML strategy achieved a net Sharpe of 1.240 and daily ES95 of 0.876%, compared with 0.725 and 1.015% for 63-session momentum confirmation. Estimated annualized portfolio risk differed (3.94% versus 4.73%). Both paired 95% intervals for the differences included zero. These exploratory results do not establish a timing advantage at comparable risk.

- [Signal specification](../trading_signal/qf2_v1_8_8_trading_signal_proposal_r2.md)
- [Backtest report and calibration plot](../trading_signal/v1.8.8/README.md)
- [Course research report](../trading_signal/v1.8.8/course_report_v1_8_8.md) and [editable presentation](../trading_signal/v1.8.8/presentation/Qf2_v1.8.8_研究簡報.pptx)
- [Yearly diagnostics](../trading_signal/v1.8.8/results/annual_diagnostics.csv), [market contributions](../trading_signal/v1.8.8/results/market_contributions.csv), and [entry opportunities](../trading_signal/v1.8.8/results/entry_opportunities.csv)
- [Code](../trading_signal/v1.8.8/signal_backtest.py) and [results](../trading_signal/v1.8.8/results)
