# 驗證與重現

[專案首頁](../README.md) · [交易訊號研究](../trading_signal/README.md) · [Q95 研究存檔](../project_reports/README.md)

## 已發布結果的離線驗證

在儲存庫根目錄執行下列指令，核對已保存的結果。此步驟不下載行情或重新訓練。

```sh
python trading_signal/verify_published.py
```

### v1.10.0 <a id="v1100"></a>

[交付紀錄](../trading_signal/v1.10.0/delivery.json) 記錄 24,800 條重播與 9,280 條獨立抽驗路徑。公開驗證會核對研究檔案、兩段共 12,400 筆目標抽樣的 B1−V 差額及主要績效表，不會重新訓練模型或執行完整回測。

[原始工作流程](../trading_signal/v1.10.0/RUNBOOK.md) 供持有本機輸入的研究者參照。原始執行程序的 CPU 時間為 5,815.59 秒。程序紀錄、批次暫存及原始行情未隨附。公開版將該流程中的本機進度連結改指本節，核對雜湊時還原該連結。原始交付清單保留完整路徑供追溯。

### v1.9.7 至 v1.9.9

v1.9.7 保留驗收清單與研究輸出。凍結的 R2 計畫中 daily.csv 是本機行情，公開版只提供[資料來源](../trading_signal/v1.9.4/data/sources.csv)。完整重播還需要 v1.9.6 的本機快照及由其重建的中間資料。v1.9.8 依 audit.json 核對程式和結果。v1.9.9 另附發布清單，使用 NumPy 與 pandas 可在工作副本執行 `python trading_signal/v1.9.9/compare.py` 重建三張表。

### v1.9.2 至 v1.9.6

v1.9.6 的 README 於 64d75fc 移除發布前的狀態文字，舊版原稿和該次修訂均有原始雜湊。各版 README 加入[代號說明](notation.md)後，離線驗收依[修訂前後的雜湊](../trading_signal/report_hashes.json)核對現行文件，研究結果仍用原清單驗證。原始交付清單未變更。完整重播另需[行情來源](../trading_signal/v1.9.4/data/sources.csv)及 [v1.9.4 清單](../trading_signal/v1.9.4/results/audit.json)所列相同快照。請自行取得有使用權的檔案，現行下載結果可能不同。未附原始行情、批次暫存或本機環境。v1.9.6 的 delivery.json 與 verification.json 保留原執行紀錄，公開版 checkpoint 已移除本機路徑。v1.9.2 的 run_manifest 記錄原始工作區，舊版換行、v1.8.8 說明文件及未在本輪呼叫的 v1.8 paired_inference 選用參數與遠端有差異。v1.9.6 的 RUNBOOK 的 verify.py、delivery.py 指令限原始工作目錄。

## 早期實驗的執行順序

Use Python 3.14 with the [tested dependencies](../project_reports/v1.3/requirements-stage2.txt). Select that environment as the Jupyter kernel. Open the desired notebook from the repository root or its version directory and run all cells. Each notebook writes to its own results directory. The new versions share the [frozen inputs](../project_reports/v1.3/manifest.json) and Stage 2 implementation in v1.3.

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
