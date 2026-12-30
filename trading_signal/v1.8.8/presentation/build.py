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

from mathparts import math_page, bundle, STYLE, SCRIPT
def slide(title,body,lesson):
    i=len(slides)+1
    if i==2:
        body=chart('cumulative_gap.png','Daily ML minus momentum profit in percentage points')
    if i==24:
        body='<div class="pair">'+body+'<div><h2>Reading the dotted line</h2><p>On the diagonal, forecast and observed win rates agree.</p><p>In one calibrated group the model predicted <b>45.0%</b>. The observed rate was <b>54.4%</b>.</p></div></div>'
    if i==25:
        body=chart('threshold_sweep.png','Net Sharpe by annual cutoff. The original pair is outlined.')
        lesson='57 of 81 pairs beat momentum. Sharpe ranged from 0.38 to 1.27. The original rule scored 1.240.'
    if i==27:lesson='All risk gaps exceeded 0.25 pp. ML minus momentum Sharpe was +0.515 (95% interval −0.138 to +1.361).'
    if i==29:body=lines('ML was flat when momentum lost 6.87 percentage points.','Trade ranking was near chance (AUC 0.492).','The Sharpe ratio varied with the cutoff, and risk differed across strategies.')
    chapter=next(t for k,t in [(1,'Futures trend following'),(4,'The performance gap'),(7,'Research design'),(12,'Position sizing'),(20,'Entry decisions'),(24,'Performance and forecasts'),(28,'Sensitivity and risk'),(29,'Conclusion')] if i<=k)
    title,body,lesson=math_page(i,title,body,lesson)
    slides.append(f'<section id="s{i}"><header>QF II　 /　 {chapter} <b>{i:02}　/　29</b></header><h1>{title}</h1><article>{body}</article><footer>{lesson}</footer></section>')
def lines(*items):
    return ''.join('<p>'+x+'</p>' for x in items)


slide('Can machine learning<br>improve entry timing?',
      '',
      '楊皓鈞　 /　 張哲維　　　　 2 January 2024 – 25 November 2026')
slide('The lead emerged in the final 40 days',chart('cumulative_gap.png','Cumulative ML minus momentum net profit in percentage points'),
      'The gap was just 0.045 percentage points on 30 September 2026.')
slide('Nasdaq futures drove most of the late gap',table('1 Oct – 25 Nov 2026|Nasdaq-100|Gold|WTI crude|Total','ML filter|0.000|0.000|0.000|0.000','63-day momentum|−6.191|0.000|−0.678|−6.869'),
      'Net contributions in percentage points of the initial $1 million, after trading costs.')
slide('The cutoff date changes the picture',table('Through 2026|ML filter|Momentum|ML lead','26 February|20.142%|18.289%|+1.853 pp','30 September|20.142%|20.097%|+0.045 pp','25 November|20.142%|13.229%|+6.914 pp'),'Momentum first caught up, then fell behind. ML held no positions after the February exit.')
slide('Overview',lines('What is common to all four strategies?','How does a forecast change the next order?','Can the classifier rank profitable trades?','Does the result survive changes to the probability threshold?'),
      'We compare timing rules while tracking the risk each strategy actually took.')
slide('How a trend becomes an order',
      table('Stage|Decision|Output',
            '1　Trend|Use the 252-day price change.|Long or short',
            '2　Sizing|Target 12% annual portfolio risk.|Candidate contracts',
            '3　Loss budget|Estimate the 95th percentile of loss.|Size limit before rounding',
            '4　Strategy|Apply one of four rules below.|Proposed position',
            '5　Execution|Apply portfolio caps and trade at the next close.|Daily net profit'),
      'The four rules use the loss limit alone, 63-day momentum, an ML probability filter or fixed scaling.')
slide('Background and market data',table('Market|Yahoo Finance series|Contract','Nasdaq-100|NQ=F|E-mini Nasdaq-100','Gold|GC=F|COMEX Gold','Crude oil|CL=F|WTI Crude Oil')+lines('731 trading days. Each strategy starts flat with $1 million.'),
      'Continuous prices can include roll gaps. The simulation omits explicit rolls and their costs.')
slide('The 252-day trend sets direction','',
      'The 12% annual risk target applies before contract and portfolio limits.')
slide('A separate tree sets the loss budget limit','',
      'All four strategies share this loss model.')
slide('Why the 95th percentile penalizes underestimation', '',
      'For equal errors, underestimating loss costs 19 times as much as overestimating it.')
slide('How two proposed contracts become one','','One contract fits the loss budget. The entry rule still has to approve it.')
slide('Four ways to handle a proposed increase',table('Strategy|Rule','Q95 alone|Accept the contract limit K.','63-day momentum|Require the 63-day move to agree with the trend.','ML filter|Require a valid forecast at or above the annual threshold.','Fixed scaling|Multiply continuous size by a fixed factor before rounding.'),
      'Notional caps are 75% per market and 150% in total. Planned annual portfolio risk is capped at 10%.')
slide('What does the classifier predict?',table('Time|Action','Close t|Compute features and the trend direction s.','Close t + 1|Enter one contract if eligible.','Close t + 2|Exit and deduct costs on both sides.')+lines('<em>Y = 1 if s × multiplier × price change exceeds both costs, else 0</em>'),
      'Each side costs 5 basis points of traded notional, subject to the notional floor.')
slide('From eleven inputs to a probability','',
      'Validation log loss selects the model. A separate year estimates a and c.')
slide('How the two classifiers learn from errors', '',
      'Both models predict a one-day net win. The tree model adds 60 trees of depth at most two.')
slide('The annual rule uses only earlier observations',table('Test|Fit through|Select|Calibrate|Set limits|Model|Cutoff','2024|2020|2021|2022|2023|Logistic|46.883%','2025|2021|2022|2023|2024|Tree|0%','2026|2022|2023|2024|2025|Logistic|50.024%'),
      'The settings are fixed within each test year. Positions carry across years.')
slide('How we choose the annual entry cutoff', '',
      'The 30% minimum applies to the prior year only. If no cutoff qualifies, we use Q95 alone.')
slide('Three markets, one entry on 2 January 2024',table('Market|Direction|Win forecast|Cutoff|Next close','Nasdaq-100|Long|47.262%|46.883%|Long 1','Gold|Long|46.836%|46.883%|Flat','WTI crude|Short|46.630%|46.883%|Flat'),'Momentum agreed with all three trends. The ML filter accepted only Nasdaq futures.')
slide('A crude oil signal on 1 October 2026','',
      'The trend allowed a long position. The probability filter blocked it.')
slide('Why the ML strategy stayed flat',table('26 Feb – 24 Nov 2026|Eligible days with K ≥ 1|Passed ML cutoff','Nasdaq-100|27|0','Gold|0|0','WTI crude|75|0'),
      'The final position closed on 26 February 2026. The portfolio ended 190 consecutive days flat.')
slide('ML had the highest Sharpe and took less risk than momentum',table('Strategy|Net profit|Daily ES95|Annual risk|Sharpe|Drawdown','Q95 alone|10.71%|1.044%|4.94%|0.573|9.62%','Momentum|13.23%|1.015%|4.73%|0.725|7.20%','ML filter|20.14%|0.876%|3.94%|1.240|5.88%','Fixed scaling|11.57%|0.633%|3.08%|0.911|5.28%'),
      'Net profit and daily ES95 use initial capital. ES95 averages losses in the worst 5% of days.')
slide('The largest annual gap came in a losing year',table('Year|ML net|Momentum net|ML flat days|Momentum flat days','2024|+8.40%|+6.41%|33 / 252|5 / 252','2025|+14.30%|+14.17%|0 / 252|4 / 252','2026 to 25 Nov|−2.56%|−7.35%|190 / 227|124 / 227'),'In 2026 the ML strategy took 0.66% average annual risk versus 2.33% for momentum.')
slide('The classifier ranked trades near chance',table('1,989 labeled market-days|AUC|Brier score','Raw forecast|0.508|0.25028','Calibrated forecast|0.492|0.25172','Constant within each year|—|0.25182')+lines('An AUC of 0.5 corresponds to random ranking. Lower Brier scores mean smaller squared probability errors.'),
      'The calibrated forecast barely improved on the annual base rate.')
slide('Calibration and the holding period',chart('calibration.png','Raw and calibrated probabilities versus observed win rates'),
      'The forecast covers one day. An ML position lasted 20.7 days on average.')
slide('Changing the cutoffs changed the result',chart('threshold_sweep.png','Sharpe under 81 threshold combinations with published pair outlined'),
      'Sharpe ranged from 0.38 to 1.27. The original rule produced 1.240.')
slide('Higher cutoffs sometimes made no difference',table('2026 cutoff|Sharpe|Annual risk|Position changes','49.489%|0.625|4.558%|180','49.774%|1.020|4.323%|168','49.920%|1.238|3.948%|162','50.024% (original)|1.240|3.937%|160','50.291%|1.240|3.937%|160'),'The 2024 cutoff stays at 46.883%. Every row uses the same 731 days.')
slide('Tail loss depends on the comparison',table('ML minus benchmark|Daily ES95 gap|95% interval (pp)|Risk gap','Momentum|−0.139 pp|[−0.353, +0.016]|−0.79 pp','Fixed scaling|+0.243 pp|[+0.012, +0.491]|+0.86 pp','Q95 alone|−0.168 pp|[−0.378, −0.014]|−1.00 pp'),
      'Risk gaps exceeded 0.25 pp. The Sharpe gap vs. momentum was +0.515 (95% interval −0.138 to +1.361).')
slide('Rounding weakened the fixed scaling control','',
      'Average estimated risk in 2024 was 1.64% for fixed scaling and 5.59% for ML.')
slide('Conclusion',lines('Almost the entire lead came while the ML strategy was flat and momentum lost money.','The classifier ranked trades near chance. The observed Sharpe depended on the threshold and the strategies took different risks.'),
      'These results do not establish an ML timing advantage.')
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qf2 · Futures entry timing</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#10283b;background:#10283b;font:2.05cqw/1.4 Arial,'Microsoft JhengHei',sans-serif}main{container-type:inline-size;margin:auto;width:min(100vw,177.7778dvh)}section{display:none;background:white;aspect-ratio:16/9;padding:3cqw 5cqw 4cqw;position:relative}section.active{display:flex;flex-direction:column}
header{font-size:1.18cqw;color:#00695e;letter-spacing:.09em;font-weight:bold}header b{float:right}h1{font-size:3.56cqw;line-height:1.15;margin:1.25cqw 0}article{flex:1;min-height:0;display:flex;flex-direction:column;justify-content:center;gap:1.4cqw}p{margin:0}strong{font-size:4cqw;color:#007568}em{font:2.2cqw Georgia;color:#00695e}table{border-collapse:collapse;font-size:1.75cqw}td,th{padding:1cqw;text-align:right;border-bottom:1px solid #bfd2d9}th{text-align:right;background:#10283b;color:white}td:first-child,th:first-child{text-align:left}img{min-height:0;object-fit:contain;max-width:100%;height:100%}footer{color:#00695e;font-weight:bold;font-size:1.65cqw;margin-top:1.2cqw}nav{position:fixed;bottom:.15rem;right:.4rem}button{border:0;background:#10283b;color:white;font-size:14px;padding:4px 11px;cursor:pointer}section:first-child{background:#10283b;color:white}section:first-child header,section:first-child footer,section:first-child strong{color:#75dbcc}
@page{size:16in 9in;margin:0}@media print{main{width:100%}section{display:flex;flex-direction:column;break-after:page}nav{display:none}body{print-color-adjust:exact}}
body{font-size:2cqw}main{margin-top:max(0px,calc((100dvh - 56.25vw)/2))}section{padding:2.8cqw 5cqw 3.9cqw}header{text-transform:uppercase;font-size:1.25cqw}h1{font-size:3.47cqw;letter-spacing:-.038em}article{line-height:1.38;gap:1.7cqw}header b{font-variant-numeric:tabular-nums}footer{font-size:1.66cqw;line-height:1.24}table{font-size:1.86cqw;font-variant-numeric:tabular-nums}td,th{padding:1.05cqw .85cqw}th{font-size:1.64cqw}#s3 tr:last-child,#s4 tr:last-child,#s18 tr:nth-child(2),#s21 tr:nth-child(4),#s22 tr:last-child,#s23 tr:nth-child(3),#s26 tr:nth-child(5){background:#def4ef;color:#005b52;font-weight:700}#s1 h1{margin:auto 0;font-size:5.9cqw;line-height:1.12;letter-spacing:-.035em}#s1 article{display:none}#s1 article{max-width:95%}.eq{font:2.73cqw Georgia,serif;color:#006457;text-align:center;padding:.75cqw 0}.frac{display:inline-flex;flex-direction:column;vertical-align:middle;font-size:.94em;line-height:1.32}.frac span:first-child{border-bottom:.14cqw solid currentColor}.frac span{padding:0 .45cqw}sup,sub{font-size:.58em}.pair{display:grid;height:100%;grid-template-columns:54% 44%;align-items:center;gap:2%;min-height:0;grid-template-rows:100%}.pair h2{font-size:2.35cqw}.pair p{margin:1.6cqw 0}.pair b{color:#00695e}#s25 img{width:100%;object-fit:contain}#s25 h1,#s2 h1{margin:.7cqw 0}#s29 article p{font-size:2.4cqw}#clock{font:1.3cqw monospace;background:#10283b;color:#75dbcc}nav{background:#10283b;display:flex;align-items:center}button{font-size:clamp(10px,1.05cqw,16px)}@media print{main{margin:0}nav{display:none}}

#s21 h1{font-size:3.05cqw}#s25 article{margin:0 -2cqw}#s14 .eq sub{vertical-align:sub}#s14 .eq sup{vertical-align:super}#s12 td+td,#s13 td+td,#s12 th+th,#s13 th+th{text-align:left}#s12 td:first-child{width:25%}#s5 article p{font-size:2.5cqw;border-bottom:1px solid #ccdcdf;padding-bottom:1.1cqw}#s6 td,#s6 th{text-align:left}#s6 tr:nth-child(5){background:#def4ef;color:#005b52;font-weight:bold}
#s6 td{font-size:1.68cqw}#s8 .step .formula,#s15 .step .formula,#s17 .step .formula{font-size:1.81cqw}
#s10 h1{font-size:3.18cqw}#s10 th,#s10 td{text-align:center}#s10 th:first-child,#s10 td:first-child{text-align:left}
#s10 .formula{font-size:1.86cqw}
</style>"""+bundle()+"<style>"+STYLE+"""</style><main>"""+''.join(slides)+"""</main><nav><button onclick="full()">F · 全螢幕</button><output id="clock"></output><button onclick="timer()">T · 計時</button><button onclick="go(i-1)" aria-label="Previous">←</button><button onclick="go(i+1)" aria-label="Next">→</button></nav>
<script>
"""+SCRIPT+"""const stops=[65, 151, 225, 320, 395, 463, 545, 658, 774, 845, 936, 1040, 1127, 1194, 1274, 1361, 1443, 1534, 1640, 1730, 1840, 1934, 2019, 2106, 2193, 2272, 2384, 2463, 2520];
let started=null,spent=0,enabled=false;
function tick(){if(!enabled)return;let t=Math.floor((spent+(started===null?0:performance.now()-started))/1000);
const f=x=>String(Math.floor(x/60)).padStart(2,'0')+':'+String(x%60).padStart(2,'0');
let box=document.getElementById('clock');box.textContent=(started===null?'暫停 ':'已講 ')+f(t)+' / 本頁結束 '+f(stops[i]);box.style.color=t>stops[i]?'#ffbc8f':'#75dbcc'}
function timer(){document.querySelector('nav').classList.add('running');enabled=true;if(started===null)started=performance.now();else{spent+=performance.now()-started;started=null}tick()}
setInterval(tick,300);
const pages=[...document.querySelectorAll('section')];let i=0;
function go(j){pages[i].classList.remove('active');i=Math.min(pages.length-1,Math.max(0,j));pages[i].classList.add('active');tick();history.replaceState(null,'','#s'+(i+1))}
go((parseInt(location.hash.slice(2))||1)-1);
onkeydown=e=>{if(e.ctrlKey||e.altKey||e.metaKey)return;if(e.key.toLowerCase()==='f')full();if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();go(i+1)}if(['ArrowLeft','PageUp'].includes(e.key))go(i-1);if(e.key.toLowerCase()==='t')timer();if(e.key.toLowerCase()==='r'){started=null;spent=0;enabled=false;document.querySelector('nav').classList.remove('running');document.getElementById('clock').textContent=''}if(e.key==='Home')go(0);if(e.key==='End')go(pages.length-1);};
</script></html>"""
(HERE/'course.html').write_text(html,encoding='utf8')
