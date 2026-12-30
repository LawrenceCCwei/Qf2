# v1.8.8 課程重現

[正式報告](../trading_signal/v1.8.8/course_report_v1_8_8.md) · [使用的行情](../project_reports/v1.3/manifest.json)

在儲存庫根目錄使用 Python。離線驗證只需標準函式庫，核對已保存的檔案與數字，無須下載行情。

```sh
python trading_signal/verify_published.py
```

如要重新估計，請在乾淨副本執行下列指令。回測會寫入 results，套件或平台差異可能造成浮點末位與圖檔位元組不同。保留 v1.8.9 的原始診斷表作交叉檢查。

```sh
python -m pip install -r project_reports/v1.3/requirements-stage2.txt
python trading_signal/v1.8.8/signal_backtest.py
python trading_signal/v1.8.8/diagnostics.py
python trading_signal/v1.8.8/threshold_sweep.py
python trading_signal/v1.8.8/course_evidence.py
python trading_signal/v1.8.8/presentation/build.py
python trading_signal/verify_published.py
```

門檻重播僅需已保存的預測與原始行情，不重新估計模型。原始候選以配對年選擇，重播結果只作敏感度分析。v1.8.9 的多日、安慰劑實驗不屬於主回測。

### 離線數學簡報

直接開啟已附的 HTML 即可離線播放。重新產生簡報時，首次執行 build.py 會從 npm 下載 KaTeX 0.16.22，核對 SHA-512 後快取至家目錄下的 .cache/qf2。可事先將 katex-0.16.22.tgz 放在該目錄。公式排版程式、字型、授權文字和圖表都嵌入 HTML。
