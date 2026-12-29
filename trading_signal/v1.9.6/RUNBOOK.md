# v1.9.6 執行與重現

[研究報告](README.md) · [執行紀錄](checkpoint.md) · [核心驗收](verification.json) · [最終驗收](delivery.json)

在專案根目錄開啟 PowerShell。僅用本機行情快照及前版已驗收資料。執行環境見 [audit.json](results/audit.json)，勿開啟 Python -O，驗收使用 assert。已結束的目錄保留不動。以下先驗證現有結果，不啟動完整訓練或重播。

~~~powershell
Set-Location 'trading_signal/v1.9.6'
$py = '../../nq_daily_ml/.venv/Scripts/python.exe'
& $py verify.py
& $py delivery.py
~~~

verify.py 會核對 v1.9.4 的 33 檔與 v1.9.5 的 25 檔，檢查 Journal 中所有批次、輸出雜湊、兩段帳本、抽樣編號與四格選擇，並重估 16 個抽查編號。delivery.py 再核對最終文件及獨立驗算。run/state.json 的 paused 表示協調器已退出，remaining_s 僅計協調器內時間。完成狀態另見 delivery.json。整個目錄移動後，Journal 的絕對輸入路徑會不符，請在原路徑驗證或另建乾淨目錄。

## 完整重現

保留原目錄。在 trading_signal 下另開同層版本目錄，只複製本版所有 .py、RESEARCH_PLAN.md、RESUME.md，進入新目錄後依序執行下列各行。若任一步失敗先排錯。只有本次實際執行使用時間截止；重現時直接固定已驗收的 1,675 個編號。control.py 的 setup.start 為原研究起點，重現時以新 sessions 時間為準，勿將原執行時數算入。

~~~powershell
$py = '../../nq_daily_ml/.venv/Scripts/python.exe'
& $py control.py
& $py baseline.py
& $py paths.py
& $py attribution.py
& $py resample.py 1000
& $py resample.py 10000
& $py stress.py
& $py replay.py 1675
& $py manual.py
& $py event_summary.py --save
& $py verify.py
& $py check_fits.py
& $py check_events.py
& $py check_interventions.py
~~~

原始抽樣為每格首 1,000 次，擴充至每格 10,000 次，首批只計一次。種子為 [20261202, 期間代碼, 區塊長度, 抽樣編號]，主段代碼 1，歷史代碼 2。明細在 run/batches/fit_*.csv，每批 25 個編號各 3 個模型。原始第 0 次另存 [歷史段](results/history_zero.csv) 與 [主段](results/main_zero.csv)。原批次如中斷，先查 PID 及進度，無活動程序才重下同一階段命令。完成彙整後不要再往既有目錄追加抽樣。程式與資料版本若有差異，另建目錄。

實際事後重播使用 replay.py 10000 2026-12-29T13:09:27，時間為 UTC，過截止點只完成當前一對批次。取兩種區塊共同前綴，不以績效截斷。每批明細為 run/batches/events_*.csv.gz。_01 表示 α＝0.01，_10 表示 α＝0.1。same_direction 是原警報分歧以原方向出現，joint 再要求成交及成交後持倉均不同。equal_start_joint 再要求該市場期初持倉相同。單一案例標準誤上限約 1.22 個百分點。它和選參精度的 0.50 個百分點門檻是兩個分母。

## 獨立驗算與修正

- [選參](results/fit_reconciliation.csv)以日期出現次數重建標準化、均值、配對年預測及誤差。誤差欄為每格三個候選中最大絕對差除以 1 加參照絕對值，逐項計算後取最大。max_abs_balance 為各候選訓練預測均值除以訓練目標均值後與 1 的最大距離。
- [事件](results/event_reconciliation.csv)按日期將相同持倉和警報合併計算，以直接次序統計量驗證門檻。核對兩種抽樣各 1,675 次、兩模型與 64 筆事件，共 428,800 筆。沿用原特徵和目標，獨立重算執行邏輯。
- [替換](results/intervention_reconciliation.csv)從空倉逐日重建 122 條單次與 88 條整段路徑，逐筆比對部位、成交、費用、淨差與 ES95。首個目標日期與首個成交日期分開。
- 早期整段覆蓋假設漏掉 3 筆隔日不可交易，改為分開記錄。Windows 暫時拒絕狀態更新，改為有限重試，未登記批次按原 ID 重算。跨資料夾結果改以 run 下的 manifest 登記。獨立核對改用有分數的配對年日期，處理缺報價零成交、缺名目金額維持持倉及欄位順序。上述修正均未改動前版策略或已驗收模型。詳細錯誤見 checkpoint.md。Pandas 提示 float_precision 將停用，本次版本仍能執行。
- 本版不包含逐月合約、可執行換月或真實逐筆滑價驗證。跨期估計、配對抽樣與事後案例都是既有資料的敏感性檢查。
