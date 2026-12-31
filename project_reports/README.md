# 期末研究的程式與資料依賴

[回到課程報告](../trading_signal/v1.8.8/course_report_v1_8_8.md) · [完整歷史](https://github.com/LawrenceCCwei/Qf2/tree/9a2b20c47c49d23bf121b85a224bc41c13712d90/project_reports)

這裡只保留主策略與機率診斷所需的程式、行情及凍結資料。從 [v1.8.8 主程式](../trading_signal/v1.8.8/signal_backtest.py) 執行回測，步驟見[重現說明](../docs/reproduce.md)。若要單獨執行舊版實驗或查閱舊報告與 Notebook，請使用上方的完整歷史。

- [v1.3](v1.3/) 保存三市場行情、合約規格與基礎部位規則。
- [v1.6](v1.6/) 與 [v1.7.2](v1.7.2/) 提供策略模擬與分位數風險模型。
- [v1.8](v1.8/)、[v1.8.4](v1.8.4/) 和 [v1.8.6](v1.8.6/) 提供共用匯入鏈、風險限制和凍結預測。

主回測會讀取 [Q95 預測](v1.8.6/results/forecasts.csv)，v1.8.9 的策略比較則會讀取[基準帳本](v1.8.6/results/ledger.csv)。
