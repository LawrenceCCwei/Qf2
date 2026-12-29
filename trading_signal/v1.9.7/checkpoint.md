# v1.9.7 R3 研究紀錄

2026-12-29T22:17:54.3606059+08:00 依使用者要求以 R3 補充 R2。R2 SHA256 670ff67e79fd29a74d973c0a04a5e1b2394972d17ae8a7260199258e818bd5f4，R3 90D75D4C5AC3F1638EDED4668E561E7A426B55A24783581DE94CFF7BE19ACA31。未見既有執行程序或回測輸出。check_plan_r2.py 通過 253 筆、15 雙市場日與 153 筆一口。開始 A。

- 2026-12-29T22:22:26+08:00 A history results_r2/history_audit.csv、history_base.csv、history_events.csv，148 路徑，最大帳本誤差 USD 0。

- 2026-12-29T22:23:45+08:00 A main results_r2/main_audit.csv、main_base.csv、main_events.csv，120 路徑，最大帳本誤差 USD 0。

- 2026-12-29T22:24:00+08:00 A 兩段通過，事件分母、九格與策略分解見 results_r2/flips.csv、cross.csv、B1_minus_Q.csv。下一步 B。

- 2026-12-29T22:24:09+08:00 B history results_r2/history_mechanism.csv，691 個 B1 加碼機會，加法最大差 6.94e-18 pp。

- 2026-12-29T22:24:11+08:00 B main results_r2/main_mechanism.csv，360 個 B1 加碼機會，加法最大差 0 pp。

- 2026-12-29T22:24:11+08:00 B 通過，下一步 C 先核單日標籤。

- 2026-12-29T22:24:42+08:00 C history results_r2/history_labels.csv、history_models.csv，Y1 1898 筆，最大誤差 USD 0，共同訓練列 588。

- 2026-12-29T22:25:06+08:00 C main results_r2/main_labels.csv、main_models.csv，Y1 1927 筆，最大誤差 USD 0，共同訓練列 1036。

- 2026-12-29T22:25:07+08:00 C 通過，共同訓練鍵與特徵雜湊一致，下一步 D。

- 2026-12-29T22:26:33+08:00 獨立抽查原引擎 30 條，最大淨差 USD 0，四組預測日與門檻通過。附加誤差集中度為事後描述。

- 2026-12-29T22:26:40+08:00 D history 441 組倍率，22 條帳本，固定版重現誤差 ≤ 1e-6 USD，見 results_r2/history_metrics.csv。

- 2026-12-29T22:28:02+08:00 D main 441 組倍率，22 條帳本，固定版重現誤差 ≤ 1e-6 USD，見 results_r2/main_metrics.csv。

- 2026-12-29T22:28:54+08:00 D 完成，results_r2/decision.csv、intervals.csv、effects.csv、sensitivity.csv。共 320 個區間，無效抽樣 0。

- 2026-12-29T22:31:10+08:00 R3 完成。verify97.py 已核對輸入、882 個倍率、44 份帳本、交易費與績效，未出現失敗鍵。交付 README、RUNBOOK 與 verification.json。保留原基準，未發佈。
