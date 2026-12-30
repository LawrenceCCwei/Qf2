# Qf2｜機器學習能降低期貨趨勢策略的尾部風險嗎？

**保留單日損失預警（B1），以波動率預警（V）作對照。** 基準持倉採候選口數的 0.775 倍。 調整口數後，兩段平均年化持倉風險差都低於 0.10 個百分點。機器學習組在最差 5% 交易日的平均損失（日 ES95）略低，主段 Sharpe 卻落後，現有證據未支持穩定優勢。

[代號與公式](docs/notation.md) · [最新研究 v1.10.0](trading_signal/v1.10.0/README.md) · [完整比較表](trading_signal/v1.10.0/results/effects.csv) · [驗證與重現](docs/reproduce.md)

## 期末報告（45 分鐘）

[完整簡報（32 頁，PPTX）](trading_signal/v1.8.8/presentation/Qf2_Final_45min.pptx) · [45 分鐘報告流程](docs/final_presentation_guide.md) · [中文研究報告](trading_signal/v1.8.8/course_report_v1_8_8.md)

涵蓋 v1.7.2、v1.8.6、v1.8.8 與 v1.10.0 的研究成果、公式、策略圖表及實證限制。

## 研究方法

固定趨勢方向和依單口損失第 95 百分位（Q95）計算的風險預算，交易微型那斯達克期貨 MNQ 與微型黃金期貨 MGC。B1 以模型預測加碼的額外尾部損失，V 使用單口美元波動率預警。兩組共用成交時序與單邊 5 bps 成本。

## 動態配平後的結果

下表為 B1 減 V。風險與累計淨損益差以百分點表示，日 ES95 越低越好，Sharpe 越高越好。

| 評估期間 | 平均年化風險差 | 日 ES95 差 | Sharpe 差 | 累計淨損益差 |
| --- | ---: | ---: | ---: | ---: |
| 2020-01-02 至 2023-12-29 | +0.090 | −0.0085 | +0.013 | +0.434 |
| 2024-01-02 至 2026-11-25 | +0.087 | −0.0090 | −0.062 | −1.135 |

動態配平僅供研究比較。兩段行情都曾用於策略設計，ES95 與 Sharpe 差異的 [95% 區間](trading_signal/v1.10.0/results/intervals.csv) 均跨零，仍待新資料驗證。

## Reproduce

在儲存庫根目錄使用 Python 3.14 離線核對公開結果，無須下載行情。

```sh
python trading_signal/verify_published.py
```

[交易訊號研究索引](trading_signal/README.md) · [早期 Q95 研究](project_reports/README.md) · [課程報告](trading_signal/v1.8.8/course_report_v1_8_8.md)
