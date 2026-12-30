"""Generate the self-contained, bilingual course presentation."""
from base64 import b64encode
from pathlib import Path
from html import escape

HERE=Path(__file__).resolve().parent
R=HERE.parent/'results'
slides=[]
def table(head,*rows):
    cells=lambda r,tag: '<tr>'+''.join(f'<{tag}>{escape(x)}</{tag}>' for x in r.split('|'))+'</tr>'
    return '<table>'+cells(head,'th')+''.join(cells(r,'td') for r in rows)+'</table>'
def chart(name,alt):
    return f'<img alt="{alt}" src="data:image/png;base64,{b64encode((R/name).read_bytes()).decode()}">'
def slide(title,body,lesson,notes):
    i=len(slides)+1
    slides.append(f'<section id="s{i}"><header>QUANTITATIVE FINANCE II　 /　 FUTURES　 ·　 v1.8.8 <b>{i:02}</b></header><h1>{title}</h1><article>{body}</article><footer>{lesson}</footer><aside lang="zh-Hant">{notes}</aside></section>')
def lines(*items):
    return ''.join('<p>'+x+'</p>' for x in items)

slide('Can machine learning improve entry timing?',
      lines('<strong>6.87 of the 6.91 percentage points</strong>','of the machine learning strategy’s lead came in the final 40 trading days. It held no positions while 63-day momentum lost money.'),
      '楊皓鈞　 /　 張哲維　　　　 2 January 2024 – 25 November 2026',
      '先問一個問題。如果策略最後領先將近七個百分點，但領先幾乎都出現在沒有交易的時候，這能證明模型懂得選時嗎？今天從實際帳本回推答案。')
slide('The lead emerged in the final 40 days',chart('cumulative_gap.png','Cumulative ML minus momentum net profit in percentage points'),
      'The gap was just 0.045 percentage points on 30 September 2026.',
      '縱軸是兩組累計淨損益差除以初始資金，單位為百分點。曲線向上只代表相對績效改善。先看二月垂直線，再看九月底接近零的位置。最後橘色區間的上升全部來自動能組虧損。')
slide('Nasdaq futures drove most of the late gap',table('1 Oct – 25 Nov 2026|Nasdaq-100|Gold|WTI crude|Total','ML filter|0.000|0.000|0.000|0.000','63-day momentum|−6.191|0.000|−0.678|−6.869'),
      'Net contributions in percentage points of the initial $1 million, after trading costs.',
      '這四十天那斯達克占動能損失約九成。黃金兩組都沒有曝險。這個分解說明領先來自哪個市場，但無法告訴我們模型事前辨識了下跌，還是長期不交易剛好避開損失。')
slide('Overview',lines('What is common to all four strategies?','How does a forecast change the next order?','Can the classifier rank profitable trades?','Does the result survive changes to the probability threshold?'),
      'We compare timing rules while tracking the risk each strategy actually took.',
      '接下來先拆解從趨勢到交易的過程，再回到績效表。判斷模型要同時看預測品質、曝險、門檻敏感度與區間估計。')
slide('Background and market data',table('Market|Yahoo Finance series|Contract','Nasdaq-100|NQ=F|E-mini Nasdaq-100','Gold|GC=F|COMEX Gold','Crude oil|CL=F|WTI Crude Oil')+lines('731 trading days. Each strategy starts flat with $1 million.'),
      'Continuous prices can include roll gaps. The simulation omits explicit rolls and their costs.',
      '使用保存的 Yahoo 連續期貨日線，沒有逐月換倉。不同月份合約的價差可能被當成損益，因此不能把帳本直接等同實盤。測試資料曾用於專案開發，無法視為全新留出樣本。')
slide('The 252-day trend sets direction',lines('For each market, D is the price change over 252 observations times the dollar value of one point. Set s = sign(D).','<em>a = (s / σ) × |tanh(D / (σ√252))|</em>','<em>Candidate contracts = 0.12 × capital × a / √(252 aᵀΣa)</em>','σ is daily dollar volatility per contract. Σ is the covariance matrix of dollar changes across markets.'),
      'The 12% annual risk target applies before contract and portfolio limits.',
      '先用價格差乘上合約乘數，再看正負號。波動愈高，相同趨勢下未縮放口數愈少。使用近六十日、至少四十五筆完整變動，單口波動下限為二十五美元。三市場再一起縮放，分母為零時不持倉。')
slide('A separate tree sets the loss budget limit',lines('Q95 is the estimated 95th percentile of a one-contract loss. The tree predicts a standardized loss. Multiplying by 20-day dollar volatility gives the dollar estimate q.','<em>K = floor( min( |candidate contracts|, B / max(q, $1) ) )</em>','B is a multiple of the calibration sample’s 95th percentile of dollar losses. K is the maximum whole contract count before portfolio limits.'),
      'All four strategies share this loss model.',
      '單口損失用方向乘價格變動、乘合約乘數再變號，除以二十日單口波動。分位數樹最多六十輪，葉數在七與十五中依驗證損失選擇，每葉至少八十筆。用校準殘差修正。預算倍率依序為一點五、二點五與三。')
slide('Four ways to handle a proposed increase',table('Strategy|Rule','Q95 alone|Accept the contract limit K.','63-day momentum|Require the 63-day move to agree with the trend.','ML filter|Require a valid forecast at or above the annual threshold.','Fixed scaling|Multiply continuous size by a fixed factor before rounding.'),
      'An entry filter may block increases. Reductions and exits remain possible.',
      '動能法檢查六十三日與二百五十二日方向是否一致。ML 檢查預測機率。兩者都只過濾新增部位，方向仍由原趨勢提供。固定縮倉沒有預測，作用是檢查少承擔風險能否解釋結果。')
slide('What does the classifier predict?',table('Time|Action','Close t|Compute features and the trend direction s.','Close t + 1|Enter one contract if eligible.','Close t + 2|Exit and deduct costs on both sides.')+lines('<em>Y = 1 if s × multiplier × price change exceeds both costs, else 0</em>'),
      'Each side costs 5 basis points of traded notional, subject to the notional floor.',
      '這是建立標籤的假想往返交易。決策當天尚未知道後兩個收盤價，只有完成後才能用於訓練。實際策略看的是目標與現倉的差額，可以持續持倉，不會每天固定進出。')
slide('From eleven inputs to a probability',lines('Inputs include price moves, ranges, a volatility ratio, momentum over 21, 63 and 252 days, market identifiers and trend direction.','<em>Logistic score = b + βᵀX</em>','<em>Tree score = b₀ + 0.05 × sum of 60 shallow trees</em>','<em>Calibrated probability = 1 / (1 + exp(−(a × score + c)))</em>'),
      'Validation log loss selects the model. A separate year estimates a and c.',
      '線性模型用係數加總，樹模型逐輪加總深度最多二的樹，最後再做 Platt 校準。校準斜率可以是負值，代表原分數的排序被反轉。線性模型分別輸入動能和方向，沒有直接提供兩者一致的交互項。')
slide('The annual rule uses only earlier observations',table('Test|Fit through|Select|Calibrate|Set limits|Model|Cutoff','2024|2020|2021|2022|2023|Logistic|46.883%','2025|2021|2022|2023|2024|Tree|0%','2026|2022|2023|2024|2025|Logistic|50.024%'),
      'The settings are fixed within each test year. Positions carry across years.',
      '配對年將零及預測機率第十至八十百分位列為候選，要求開倉機會覆蓋率至少三成且尾損不高於純 Q95，再按夏普、成本與覆蓋率排序。二〇二五年有效機率全部放行，二〇二六年校準斜率為負 0.181。')
slide('A crude oil signal on 1 October 2026',table('Decision input|Observed value','Current position|Flat','Trend and contract limit|Long, at most one contract','63-day momentum|Agrees with the long trend','ML probability vs. cutoff|49.681% below 50.024%','ML order for the next close|No purchase'),
      'The trend allowed a long position. The probability filter blocked it.',
      '直接對照逐筆決策表。若已有同向三口而上限五口，未通過時最多維持三口。若上限降到兩口，必須減到兩口。反手時可以平掉舊方向。單一市場名目上限為七成五，總名目一點五倍，下單時組合年化風險上限百分之十。')
slide('Why the ML strategy stayed flat',table('26 Feb – 24 Nov 2026|Eligible days with K ≥ 1|Passed ML cutoff','Nasdaq-100|27|0','Gold|0|0','WTI crude|75|0'),
      'The final position closed on 26 February 2026. The portfolio ended 190 consecutive days flat.',
      '二月二十五日是最後一個收盤後有部位的日期。隔日平倉仍計入損益。表格計算決策日的候選資格，不要求純 Q95 有額外加碼空間。黃金全年二百二十七天上限都為零。這裡的合計是一百零二個市場日，並非一百零二筆成交。')
slide('ML had the highest Sharpe at lower risk',table('Strategy|Net profit|Daily ES95|Annual risk|Sharpe|Drawdown','Q95 alone|10.71%|1.044%|4.94%|0.573|9.62%','Momentum|13.23%|1.015%|4.73%|0.725|7.20%','ML filter|20.14%|0.876%|3.94%|1.240|5.88%','Fixed scaling|11.57%|0.633%|3.08%|0.911|5.28%'),
      'Net profit and daily ES95 use initial capital. ES95 averages losses in the worst 5% of days.',
      'ES95 是最差百分之五交易日的平均損失，七百三十一日對應三十六點五五日。夏普是日淨損益均值除以樣本標準差乘根號二百五十二。風險是成交後部位用決策時共變異數算出的年化預估值。最大回撤以權益高點為基準。')
slide('The classifier ranked trades near chance',table('1,989 labeled market-days|AUC|Brier score','Raw forecast|0.508|0.25028','Calibrated forecast|0.492|0.25172','Constant within each year|—|0.25182')+lines('An AUC of 0.5 corresponds to random ranking. Lower Brier scores mean smaller squared probability errors.'),
      'The calibrated forecast barely improved on the annual base rate.',
      '資料來自 v1.8.9 的單日診斷。基準使用各校準年全市場勝率。校準後的 Brier 僅略低於常數，還高於原始預測。這是分類器本身的證據，不能用策略夏普取代。')
slide('Calibration and the holding period',chart('calibration.png','Raw and calibrated probabilities versus observed win rates'),
      'The forecast covers one day. An ML position lasted 20.7 days on average.',
      '每組依預測值分為八組。線越貼近對角線，預測與實際頻率越一致。首日虧損仍可能在後續趨勢中回補。這個標籤無法告訴我們整段交易的勝率或獲利幅度。')
slide('Changing the cutoffs changed the result',chart('threshold_sweep.png','Sharpe under 81 threshold combinations with published pair outlined'),
      'Sharpe ranged from 0.38 to 1.27. The original rule produced 1.240.',
      '老師提供的程式固定二〇二五年的零門檻，另外兩年各九個候選交叉重播。橘框是原設定。八十一組中五十七組高於動能，中位數為 1.039。資料相同且彼此相依，不能視為八十一次獨立驗證，更不能回頭選最佳參數。')
slide('Tail loss depends on the comparison',table('ML minus benchmark|Daily ES95 gap|95% interval (pp)|Risk gap','Momentum|−0.139 pp|[−0.353, +0.016]|−0.79 pp','Fixed scaling|+0.243 pp|[+0.012, +0.491]|+0.86 pp','Q95 alone|−0.168 pp|[−0.378, −0.014]|−1.00 pp'),
      'Risk gaps exceeded 0.25 pp. The Sharpe gap vs. momentum was +0.515 (95% interval −0.138 to +1.361).',
      '固定參數後以二十日循環區塊配對抽樣一萬次。相對動能的夏普差為正 0.515，區間負 0.138 到正 1.361，和尾損差一樣都跨零。其餘兩個尾損區間沒有跨零，但方向相反，且承擔的風險都不同。')
slide('Rounding weakened the fixed scaling control',lines('In 2024, the fixed strategy multiplied each continuous proposal by 0.6 before rounding.','<strong>1.4 × 0.6 = 0.84 → 0 contracts</strong>','Without scaling, the same proposal allowed one contract. With scaling, the strategy stayed flat.'),
      'Average estimated risk in 2024 was 1.64% for fixed scaling and 5.59% for ML.',
      '這是示意口數。小部位縮放後，持倉可能直接消失。固定縮倉原本希望模擬相近風險，實際上卻產生了更大的曝險落差，不能將較低的尾損全歸功於擇時。')
slide('Conclusion',lines('Almost the entire lead came while the ML strategy was flat and momentum lost money.','The classifier ranked trades near chance. The observed Sharpe depended on the threshold and the strategies took different risks.'),
      'These results do not establish an ML timing advantage.',
      '回到開頭的問題。空倉避開損失是帳本事實，至於模型是否具備可重複的進場選時能力，這些資料還無法證明。')
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qf2 · Futures entry timing</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#10283b;background:#10283b;font:2.05cqw/1.4 Arial,'Microsoft JhengHei',sans-serif}main{container-type:inline-size;margin:auto;width:min(100vw,177.7778dvh)}section{display:none;background:white;aspect-ratio:16/9;padding:3cqw 5cqw 4cqw;position:relative}section.active{display:flex;flex-direction:column}
header{font-size:1.18cqw;color:#00695e;letter-spacing:.09em;font-weight:bold}header b{float:right}h1{font-size:3.56cqw;line-height:1.15;margin:1.25cqw 0}article{flex:1;min-height:0;display:flex;flex-direction:column;justify-content:center;gap:1.4cqw}p{margin:0}strong{font-size:4cqw;color:#007568}em{font:2.2cqw Georgia;color:#00695e}table{border-collapse:collapse;font-size:1.75cqw}td,th{padding:1cqw;text-align:right;border-bottom:1px solid #bfd2d9}th{text-align:right;background:#10283b;color:white}td:first-child,th:first-child{text-align:left}img{min-height:0;object-fit:contain;max-width:100%;height:100%}footer{color:#00695e;font-weight:bold;font-size:1.65cqw;margin-top:1.2cqw}aside{display:none;position:absolute;background:#10283bf5;color:white;inset:auto 4% 7%;padding:2cqw;font-size:1.8cqw}body.notes aside{display:block}nav{position:fixed;bottom:.15rem;right:.4rem}button{border:0;background:#10283b;color:white;font-size:14px;padding:4px 11px;cursor:pointer}section:first-child{background:#10283b;color:white}section:first-child header,section:first-child footer,section:first-child strong{color:#75dbcc}
@page{size:16in 9in;margin:0}@media print{main{width:100%}section{display:flex;flex-direction:column;break-after:page}nav,body.notes aside{display:none}body{print-color-adjust:exact}}
</style><main>"""+''.join(slides)+"""</main><nav><button onclick="go(i-1)" aria-label="Previous">←</button><button onclick="notes()">N · 講稿</button><button onclick="go(i+1)" aria-label="Next">→</button></nav>
<script>
const pages=[...document.querySelectorAll('section')];let i=0;
function go(j){pages[i].classList.remove('active');i=Math.min(pages.length-1,Math.max(0,j));pages[i].classList.add('active');history.replaceState(null,'','#s'+(i+1))}
function notes(){document.body.classList.toggle('notes')}
go((parseInt(location.hash.slice(2))||1)-1);
onkeydown=e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();go(i+1)}if(['ArrowLeft','PageUp'].includes(e.key))go(i-1);if(e.key==='Home')go(0);if(e.key==='End')go(pages.length-1);if(e.key.toLowerCase()==='n')notes()};
</script></html>"""
(HERE/'course.html').write_text(html,encoding='utf8')
