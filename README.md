# Qf2｜機器學習能降低期貨趨勢策略的尾部風險嗎？

固定趨勢方向後，比較機器學習與波動率預警如何影響加碼、交易成本和組合尾部損失。主要觀察每日 ES95、最大回撤與扣成本後的 Sharpe。

**目前保留 Amount4（α＝0.1）。** 在已研究的期間，降低正則化雖能改善部分預測誤差，後續交易績效卻沒有穩定改善。現有結果也不足以確認模型持續優於波動率基準。

## 研究入口

| 想了解的問題 | 從這裡開始 |
| --- | --- |
| 預測差異如何影響實際成交？ | [最新研究 v1.9.6](trading_signal/v1.9.6/README.md) |
| 如何核對已發布的數字？ | [離線驗證與重現](docs/reproduce.md) |
| 如何追溯先前的實驗？ | [交易訊號研究](trading_signal/README.md) · [Q95 研究存檔](project_reports/README.md) |

## 課程成果

[中文報告](trading_signal/v1.8.8/course_report_v1_8_8.md) · [績效總表](trading_signal/v1.8.8/results/summary.csv)

課程報告保留原交付時的實驗。後續研究沿用部分歷史資料，仍需新樣本驗證。

## Reproduce

在儲存庫根目錄執行下列指令，可離線驗證已發布的近期研究結果。完整重播所需行情與環境見[重現說明](docs/reproduce.md)。

```sh
python trading_signal/verify_published.py
```
