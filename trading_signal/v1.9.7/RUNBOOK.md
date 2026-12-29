# v1.9.7 R3 重現與驗收

本次在專案根目錄內執行。需要既有 Python 虛擬環境及前版資料、研究程式、v1.9.6 本機 run 快照。請勿使用 Python -O。只載入自行產生的 pickle。資料來源清單見 [inputs.json](run_r2/inputs.json)，另由 v1.9.4、v1.9.5 既有清單核對 33 與 25 個檔案。

## 只驗證現有成果

~~~powershell
$py = (Resolve-Path './nq_daily_ml/.venv/Scripts/python.exe').Path
& $py trading_signal/v1.9.7/check_plan_r2.py
& $py trading_signal/v1.9.7/verify97.py
~~~

驗收會檢查輸入、階段檔案及交付雜湊，重新計算績效、費用與事件分母。章節順序依 [R3](RESEARCH_PLAN_R3.md) 及 [R2](RESEARCH_PLAN_R2.md)。R2 的目錄名稱為相容交接保留，實際執行版本為 R3。

## 從頭重建

在同層新目錄複製本版 .py、RESEARCH_PLAN*.md 及 blocked_universe.csv。保留原目錄，勿複製 run_r2、results_r2 或 verification.json。若前版位置改變，先確認 check_plan_r2.py 的相對路徑。進入新目錄後沿用上方 $py 執行以下命令。

~~~powershell
foreach ($script in 'check_plan_r2.py','engine97.py','stage_a.py','events97.py','stage_b.py','stage_c.py','stage_d.py','inference97.py','crosscheck97.py','verify97.py') {
    & $py $script
    if ($LASTEXITCODE -ne 0) { throw $script }
}
~~~

- engine97.py 重建兩段參照及上游基準。stage_a.py 各路徑完整跑至期末，events97.py 計算符號九格與各窗口。stage_b.py 驗算部分加碼與門檻變動。stage_c.py 建標籤、估計模型與核對可預測日。
- stage_d.py 按配對年選倍率，各策略的網格暫存於 run_r2。若程式或輸入改變須使用新目錄，不得混用快取。inference97.py 做配對區間與排除檢查。crosscheck97.py 用前版引擎抽查事件與獨立門檻，額外拆解五日預測誤差。最後執行 verify97.py。交付版的 --seal 僅在報告及日誌完成後使用。
- 若中斷，先讀 [checkpoint.md](checkpoint.md) 和 run_r2 階段清單並確認程序已結束。只在相同輸入與程式下從未完成階段重跑，保留原始證據。若模型無法估計，當前腳本會停止該階段以免將缺值當放行；本次四組均收斂。
- 逐筆表 d1、d3、d5、end 為放行減擋單的美元淨差，hold 欄剔除終點調倉費差。ledger 原始金額為美元，prior_cov_risk 是小數。metrics、effects、attribution、mechanism 以初始資金百分比或百分點表示，Sharpe 無單位，mdd 是相對峰值的百分比。網格 k 為絕對倍率。scaling 的 fee 為含平舊的美元成交費。forecast 的 train 列只供描述樣本，不報訓練內模型誤差。
