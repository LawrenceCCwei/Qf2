# Qf2 v1.8.7 — Trading Signal

**狀態**：研究提案。參照 [v1.8.6 研究報告](../../project_reports/v1.8.6/course_project_v1_8_6.md) 的方向、預測、成交與績效口徑。

## 研究問題

在相同的期貨趨勢方向下，使用單口 Q95 風險預算決定何時減倉，能否在相近的持倉風險下改善扣成本後的組合 ES95？第一組比較調倉規則，第二組比較預測模型。

## 訊號定義

**Trading signal 是下一個預定收盤要買進或賣出的口數。** 252 日趨勢決定多空方向。歷史分位數、梯度提升樹與線性分位數迴歸各自預測沿該方向持有一口的標準化損失第 95 百分位，並共用同一套口數公式。

對市場 $i$，在決策日 $t$ 收盤，用校準後的分位數 $\widehat q^{\,\mathrm{cal}}_{i,t}$ 乘以當日已知的 20 日單口美元波動 $v_{i,t}$，換成單口美元風險：

$$
\widehat D_{i,t}=v_{i,t}\widehat q^{\,\mathrm{cal}}_{i,t}.
$$

令 $n^0_{i,t}$ 為帶符號的連續基準口數，$B_{i,y}$ 為市場 $i$ 在測試年度 $y$ 開始前設定的美元風險預算。依預算計算整數目標：

$$
n^{\mathrm{budget}}_{i,t}
=\operatorname{sign}(n^0_{i,t})
\left\lfloor
\min\!\left(
|n^0_{i,t}|,
\frac{B_{i,y}}{\max(\widehat D_{i,t},\,1\ \mathrm{USD/contract})}
\right)\right\rfloor.
$$

當一口的風險就超過預算，目標為零口。風險回落後可加回至趨勢基準口數。美元分母下限沿用 v1.8.6 的口徑。預測缺值時沿用原有 EWMA 回退，並單獨標記這些日期。

把整數目標送入現有名目與組合風險限制，得到最終目標 $n^{\mathrm{target}}_{i,t}$。令 $n^{\mathrm{held}}_{i,t}$ 為決策時已持有的帶符號口數，則下單訊號為：

$$
\Delta n_{i,t}=n^{\mathrm{target}}_{i,t}-n^{\mathrm{held}}_{i,t}.
$$

$\Delta n>0$ 買進，$\Delta n<0$ 賣出，$\Delta n=0$ 無委託。$t$ 收盤產生訊號，$t+1$ 預定收盤有合格報價才成交，$t+2$ 收盤後才能觀察原預測的持有期損失。單市場預算以美元衡量，組合限制沿用下單時估計年化風險，回測再以扣成本的組合 ES95 評分。

### 同日範例

現有部位與趨勢基準皆為多單 3 口，單市場預算為 US$6,000，其他下單限制皆未觸發。

| 模型 | 單口美元 Q95 | 預算允許口數 | 最終目標 | 下單訊號 |
|---|---:|---:|---:|---|
| 梯度提升樹 | US$2,000 | 3 | +3 | 0，維持 |
| 線性分位數迴歸 | US$3,000 | 2 | +2 | −1，賣出一口 |

## 回測對照

1. **固定預測，比較交易規則。** 使用原樹 Q95，對照 v1.8.6 平方根乘數與美元風險預算。
2. **固定規則，比較預測。** 以同一預算設定程序與成交規則，比較歷史 Q95、原樹 Q95 和線性 Q95。

市場別預算以校準期的單口美元參考損失為基礎，再於測試前的風險配對期選擇共同尺度，使平均估計持倉風險盡量接近 EWMA 基準。各候選使用相同的尺度搜尋規格。若受基準口數上限影響，無法接近 EWMA，則記錄風險差距並一併解讀 ES95。測試期間固定參數與交易規則。

沿用既有回測日期、整數口數、下一個預定收盤成交與每邊 5 bps 成本。主指標為淨 ES95，另報最大回撤、平均估計持倉風險、不同成交口數的市場日數、減倉次數與交易成本。每筆委託的稽核資料應能追溯預測、預算、基準口數、最終目標及成交。既有 731 日用於敏感度比較。規格鎖定後，以未參與開發的期間確認效果。

## 文獻

- Happersberger、Lohre、Nolte（2020）以事先設定的風險目標與預測風險決定曝險。本文把反比關係用於單口美元 Q95 與期貨整數口數。 [Estimating Portfolio Risk for Tail Risk Protection Strategies](https://doi.org/10.1111/eufm.12256)
- Jiang、Ma、An（2009）將 VaR 風險預算用於動態再平衡。 [The Effectiveness of the VaR-Based Portfolio Insurance Strategy](https://www.sciencedirect.com/science/article/abs/pii/S1057521909000258)
- Gârleanu、Pedersen（2013）研究有交易成本時如何調整現有部位，提供分別檢查目標口數、實際成交及成本的依據。 [Dynamic Trading with Predictable Returns and Transaction Costs](https://doi.org/10.1111/jofi.12080)
