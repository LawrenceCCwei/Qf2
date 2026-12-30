# Qf2 研究提交規範

依 [Daniel Seita 的整理原則](https://danieltakeshi.github.io/2017/07/15/how-i-organize-my-github-repositories/) 按研究目的歸檔。正式基準與探索實驗須清楚區分，舊版本索引保留在各研究目錄。

- 研究程式、報告、Notebook、結果與驗收清單按版本保存。保留凍結檔案的原始位元組。
- 期末繳交使用自含式 HTML 簡報。PowerPoint、私人筆記、額外行情快照、本機環境與運算暫存留在本機。保留既有 v1.3 回測資料。
- 提交前檢查暫存差異，按研究目的拆分提交。標題以簡短英文動詞開頭，版本相關變更列出版本與目的。
- 從根目錄執行 `python trading_signal/verify_published.py` 驗證公開結果。完整回測需求見 [重現說明](docs/reproduce.md)。
