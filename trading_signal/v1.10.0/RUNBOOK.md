# 執行、續跑與驗收

本機研究版本 v1.10.0。正式基準、原始資料及先前版本不改。主表在 [README.md](README.md)，事前規則在 [PLAN.md](PLAN.md)。本次從 2026-12-30 00:58:24 台北時間起算。實際截止、路徑數和環境版本見 [交付紀錄](delivery.json)。其中 wall_seconds 是整體經過秒數，包含開發、計算、驗證及撰寫報告。主重播程序的 CPU 時間另見 [進度檔](../../docs/reproduce.md#v1100) 最後一行，不能把並行時間相加。

## 在目前目錄驗收

從專案根目錄使用 PowerShell。保留原版虛擬環境與已驗證的 v1.9.7、v1.9.8 檔案，不需要網路。不使用 Python 的 -O 選項。

~~~powershell
$py = (Resolve-Path '.\nq_daily_ml\.venv\Scripts\python.exe').Path
Set-Location '.\trading_signal\v1.10.0'
& $py verify.py
~~~

這條命令檢查交付雜湊、舊輸入清單、全部目標批次與抽驗紀錄，從原價格、逐日部位與成交量重計 72 列績效。重抽區間以完整排序驗算 256 個上下界組合。檔案雜湊和數值斷言任一錯誤都應停止驗收。雜湊只用於檔案一致性。若尚未產生 delivery.json，程式只驗資料與計算，不能聲稱已比對交付清單。

## 完整重現

只在工作副本進行。保留相同的相對目錄、依賴版本及凍結輸入，使用空的 v1.10.0/run 與 results，在副本帶入本版程式與計畫，不帶入交付清單。勿覆寫已交付的研究紀錄。從專案根目錄先執行上方設定 $py 和 Set-Location 的兩行。

~~~powershell
& $py core.py
& $py independent.py
& $py analysis10.py
& $py diagnostics.py
& $py attribution.py
& $py targets.py 6200
& $py analysis10.py --save
& $py reconcile.py 6200
& $py verify.py
~~~

每步檢查退出碼為 0 再往下。上例會驗算全部 6,200 對編號，獨立驗算量可大於原交付。若要複製本次的抽驗範圍，最後一個 6200 改成原交付 independent_paths 除以 4。計算時間取決於硬體。重跑產生的時鐘、程序編號和路徑紀錄會不同，應比較數值、日期、口數及抽樣編號。

- core.py 產生兩段各 121 筆配對年網格、逐日帳本、動態決策及壓力績效。16 個固定及配對年帳本與舊版對照。初次以 run/inputs.json 鎖定來源。上游 pickle 限本機已核對來源。
- independent.py 以相同價格、共變異數、原始候選與分數為輸入，另行計算歷史分位數、情境 ES、限制、部位、費用與逐日損益，不重訓模型。驗算 24 本共 20,856 筆策略日和 6,940 個動態決策。結果見 [獨立對帳](results/independent.csv)。
- analysis10.py 不帶參數時重算評估日循環區塊區間、情境差、狀態及年度。每段每區塊長度均重設 NumPy default_rng(20261202)。帶 --save 時只彙整連續完整的目標批次。diagnostics.py 和 attribution.py 是額外記帳分析，沒有調整交易規則。
- targets.py 先用原目標重播核對，再以 [20261202, 期間序號, 抽樣編號] 設定各次種子，歷史為 1、主段為 2。每 10 個編號共同寫入兩段資料，CSV 原子替換後重讀並寫 SHA-256，使用單一程序寫鎖。原執行上限是 10,000 或台北時間 02:43:24 停開新批，實際為 620 批。重現時指定 6,200 才會得到同樣的樣本範圍。
- reconcile.py 以每個配對年交易日的抽中次數重算全部 12,400 個目標，檢查所有 B1−V 差額。另先取首尾編號和兩段目標極值，之後依固定種子排列其餘編號，每 10 個編號另寫一批。此次於 02:54:35 停開新批。每個編號含兩段、每段兩策略，抽驗路徑總數為 [逐次對帳表](results/reconciliation.csv) 列數的兩倍。最大誤差欄是多種指標的絕對誤差最大值。
- verify.py --preliminary 可在抽驗尚未完成時驗收其他結果。verify.py --seal 只用於本次原始交付，會建立 delivery.json 並拒絕重覆封存。清單包含本版程式、文件、表格、輸入和批次摘要，批次 CSV 另由對應摘要逐一檢查。

## 中斷或上下文耗盡

先看 [checkpoint.md](checkpoint.md)、run/progress.jsonl、run/review.jsonl 和目前程序。仍執行中的作業可自行寫入，勿再啟動相同作業。若已停止，先確認來源、上次完整批次和剩餘時間。以相同上限重新執行 targets.py，會跳過有正確雜湊的批次，未完成的一批依原種子重算。遇雜湊不一致立即保留現場並在新副本重現。彙整後再以相同抽驗範圍執行 reconcile.py，沿用原抽驗順序且只在同一套目標資料上續跑。兩個程序都接受第二個參數作為本機 ISO 日期時間上限。不要把半批或重覆編號計入報告。若需繼續新增樣本，另開版本保留本次結論。

## 檔案單位

- *_ledger.csv 的 PnL、成本、成交名目是美元，prior_cov_risk 是小數比例。position_NQ、position_GC 對應實際執行微型口數。*_trace.csv 的 day 為上游日曆整數索引，日期可見 stages.csv。年化持倉風險與日 ES95 不可直接相減。
- *_metrics.csv、effects.csv、risk_tracking.csv 與 target_draws.csv 採百分數或百分點，Sharpe 無單位。flat 是空倉日，partial 是受量限未達目標的市場日，remaining 是末日剩餘絕對口數。量限情境未計目標誤差，動態版亦無固定倍率，對應空欄保留缺值。
- counts.csv 的 fills 計開倉、同向增加及反手新倉的市場日，units 才是口數，any_trade 也含減倉。common.csv 的 first、second 為同一交易流程的兩次檢查。same_state_changes.csv 每次都以 B1 原始持倉為起點，不能當成獨立 P85 帳本。
- market_effects.csv 的 NQ_es 和 GC_es 以各策略本身最差 5% 的組合損益日計算市場貢獻再作差。tail_overlap 為兩份正規化尾部權重逐日取較小值後加總。regimes.csv 的狀態是描述性切分。
