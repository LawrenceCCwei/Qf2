"""Offline KaTeX assets and v1.8.8 slide equations. No dependencies at show time."""
from base64 import b64encode
from html import escape
from pathlib import Path
import hashlib
import io
import re
import tarfile
import urllib.request

def bundle():
    cache = Path.home()/'.cache'/'qf2'/'katex-0.16.22.tgz'
    digest = '5c21d1754c3895fdd22816897b812f82a22e5b090f4a8f57a1e3bc1a3416f78069ed35aff61361cd98d9f8e1fdc9fd5498bca06fb0c84f91921508b2b75eb362'
    if cache.exists():
        blob=cache.read_bytes()
    else:
        with urllib.request.urlopen('https://registry.npmjs.org/katex/-/katex-0.16.22.tgz',timeout=45) as response:
            blob=response.read()
    if hashlib.sha512(blob).hexdigest()!=digest:
        raise ValueError('KaTeX archive checksum mismatch')
    if not cache.exists():
        cache.parent.mkdir(parents=True,exist_ok=True)
        cache.write_bytes(blob)
    with tarfile.open(fileobj=io.BytesIO(blob)) as z:
        asset=lambda f:z.extractfile('package/'+f).read()
        css=asset('dist/katex.min.css').decode()
        def embed(m):
            font=b64encode(asset('dist/'+m[1])).decode()
            return 'src:url(data:font/woff2;base64,'+font+') format("woff2")'
        css=re.sub(r'src:url\((fonts/[\w.-]+\.woff2)\)[^}]+',embed,css)
        assert 'url(fonts/' not in css
        js=asset('dist/katex.min.js').decode().replace('</script',r'<\/script')
        return '<!-- KaTeX 0.16.22\n'+asset('LICENSE').decode()+'--><style>'+css+'</style><script>'+js+'</script>'

def eq(source):
    return '<div class="formula">'+escape(source)+'</div>'

def step(label,source):
    return '<div class="step"><b>'+label+'</b>'+eq(source)+'</div>'

def math_page(i,title,body,lesson):
    if i==3:
        body+=eq(r'\mathrm{PnL}_{t,m}=h_{t-1,m}\,M_m(P_{t,m}-P_{t-1,m})-C_{t,m}')
        lesson='Prior holdings h × point value M × price change, less costs C. The table shows totals as a share of initial capital.'
    elif i==4:
        body+=eq(r'G_t=\frac{100}{W_0}\sum_{u=1}^{t}\bigl(\mathrm{PnL}^{\mathrm{ML}}_u-\mathrm{PnL}^{\mathrm{Mom}}_u\bigr)')
        lesson='G is the cumulative gap in percentage points. Both strategies start with the same capital W₀ of $1 million.'
    elif i==7:
        title='From trend direction to candidate contracts'
        body=step('1　Dollar move and direction',r'D_m=M_m(P_{t,m}-P_{t-252,m}),\quad s_m=\operatorname{sign}(D_m)')
        body+=step('2　Weight each market',r'a_m=\frac{s_m}{\sigma_m}\left|\tanh\!\left(\frac{D_m}{\sigma_m\sqrt{252}}\right)\right|')
        body+=step('3　Target 12% annual risk',r'\boldsymbol{n}^{\,0}=\frac{0.12\,W_0}{\sqrt{252\,\boldsymbol{a}^{\mathsf T}\Sigma\,\boldsymbol{a}}}\,\boldsymbol{a}')
        lesson='P is price, M is dollars per point and W₀ is starting capital. σₘ and Σ measure daily dollar volatility and covariance.'
    elif i==8:
        title='From a one-contract loss to a market budget'
        body=step('Standardized loss',r'L_{t,m}=-\frac{s_{t,m}M_m(P_{t+2,m}-P_{t+1,m})}{v_{t,m}}')
        body+=step('Tree forecast in dollars',r'q_{t,m}\approx Q_{0.95}(L_{t,m}\mid X_{t,m}),\qquad \widehat{\ell}_{t,m}=v_{t,m}\,q_{t,m}')
        body+=step('Annual budget in dollars',r'B_{y,m}=k_y\max\!\left(1,Q_{0.95}^{\mathrm{cal}}(v_mL_m)\right)')
        lesson='v is 20-day dollar volatility per contract. The calibration sample sets the reference loss. The prior year sets the multiplier k.'
    elif i==9:
        title='The budget cuts a 2.142-contract proposal to one'
        body=step('Whole-contract limit',r'K=\left\lfloor\min\!\left(\lvert n^0\rvert,\frac{B}{\max(\widehat{\ell},1)}\right)\right\rfloor')
        body+=step('Nasdaq-100, 2 January 2024',r'\frac{\$12{,}808.50}{\$6{,}965.36\ \text{per contract}}\approx 1.839\ \text{contracts}')
        body+=step('Round down',r'K=\left\lfloor\min(2.142,1.839)\right\rfloor=1')
        lesson='This rule applies when both risk forecasts are available. Otherwise the strategy uses its volatility-based fallback.'
    elif i==10:
        body+=eq(r'g^{\mathrm{Mom}}=\mathbf{1}\{s(P_t-P_{t-63})>0\},\qquad g^{\mathrm{ML}}=\mathbf{1}\{\widehat p\ \text{valid},\ \widehat p\ge\tau_y\}')
        lesson='s sets direction. A gate g of one permits entry or an increase. The annual probability threshold is τᵧ.'
    elif i==11:
        body=body.split('<p>')[0]+eq(r'Y_{t,m}=\mathbf{1}\!\left\{s_{t,m}M_m(P_{t+2,m}-P_{t+1,m})>C_{t+1,m}+C_{t+2,m}\right\}')
        lesson='The label equals one only if the trade covers both costs. Each side costs 5 basis points of notional, subject to a floor.'
    elif i==12:
        body=step('Logistic score',r'f_L(X)=b+\boldsymbol{\beta}^{\mathsf T}X')
        body+=step('Boosted tree score',r'f_T(X)=b_0+0.05\sum_{j=1}^{60}T_j(X)')
        body+=step('Calibrated win probability',r'\widehat p=\frac{1}{1+\exp[-(\alpha f+c)]}')
        lesson='X contains price moves, ranges, volatility, momentum, market indicators and direction. A separate year sets α and c.'
    elif i==13:
        body+=eq(r'\operatorname{LogLoss}=-\frac{1}{N}\sum_{i=1}^{N}\left[Y_i\log p_i+(1-Y_i)\log(1-p_i)\right]')
        lesson='Of the two models, the one with lower log loss on N validation labels wins. Positions carry across years.'
    elif i==14:
        body+=eq(r'47.262\% \ge 46.883\%\ \Rightarrow\ g_{\mathrm{NQ}}=1,\qquad 46.836\%<46.883\%\ \Rightarrow\ g_{\mathrm{GC}}=0')
    elif i==15:
        title='From entry permission to a signed order'
        body=step('Holdings aligned with trend',r'H=\max(0,s\,h)')
        body+=step('Proposed position',r'n^{\mathrm{prop}}=s\begin{cases}K,&g=1,\\ \min(K,H),&g=0.\end{cases}')
        body+=step('Order after portfolio limits',r'\Delta n=n^\ast-h')
        lesson='WTI crude, 1 October 2026. With h = 0 and K = 1, the 49.681% forecast missed the 50.024% cutoff. The order was zero.'
    elif i==16:
        body+='<p class="limit">Orders are capped at 75% of capital per market, 150% in total notional and 10% annual portfolio risk.</p>'
    elif i==17:
        body+=eq(r'r_t=\frac{\mathrm{PnL}_t}{W_0},\qquad \mathrm{Net\ profit}=100\sum_{t=1}^{T}r_t\ \%,\qquad \mathrm{Sharpe}=\sqrt{252}\,\frac{\bar r}{s_r}')
        lesson='Daily ES95 averages losses in the worst 5% of days. Sharpe uses the mean and sample standard deviation of daily returns.'
    elif i==18:
        body+=eq(r'\widehat{\sigma}_{p,t}=\frac{\sqrt{252\,\boldsymbol h_t^{\mathsf T}\Sigma_{t-1}\boldsymbol h_t}}{W_0}')
    elif i==19:
        body=body.split('<p>')[0]+eq(r'\mathrm{Brier}=\frac1N\sum_{i=1}^{N}(\widehat p_i-Y_i)^2')
        lesson='Lower Brier scores are better. An AUC of 0.5 means chance ranking. Calibration barely beat the constant forecast.'
    elif i==23:
        body+=eq(r'\mathrm{ES}_{95}=-\frac{\displaystyle\sum_{i=1}^{36}r_{(i)}+0.55\,r_{(37)}}{36.55},\qquad r_{(1)}\le\cdots\le r_{(731)}')
        lesson='The worst 5% of 731 days spans 36.55 days. Positive gaps mean larger ML losses. No pair met the 0.25 pp risk tolerance.'
    elif i==24:
        body=step('Shrink the continuous size',r'n^{\mathrm{fixed}}=s\left\lfloor\lambda_y\lvert n^{\mathrm{cont}}\rvert\right\rfloor,\qquad \lambda_{2024}=0.6')
        body+=step('Large position',r'\lfloor 0.6\times10\rfloor=6')
        body+=step('Small position',r'\lfloor0.6\times1.4\rfloor=\lfloor0.84\rfloor=0')
        lesson='Before scaling, the small position allowed one contract. In 2024 average risk was 1.64% for fixed scaling and 5.59% for ML.'
    return title,body,lesson

STYLE="""
.formula{font-size:1.94cqw;color:#006457;text-align:center;line-height:1.2}
.formula .katex-display{margin:0}
.step{display:grid;grid-template-columns:33% 67%;align-items:center;flex:1}
.step+.step{border-top:1px solid #c8d7dd}
.step b{font-size:1.75cqw;color:#294556}
.step .formula{font-size:2.10cqw}
article:has(.step){gap:0}
article:has(.formula) table{font-size:1.67cqw}
article:has(.formula) :is(td,th){padding:.72cqw .9cqw}
#s17 article:has(.formula) :is(td,th){padding:.58cqw .9cqw}
#s14 .formula,#s10 .formula{font-size:1.78cqw}
footer{font-size:1.53cqw}
.limit{font-size:1.7cqw}
:fullscreen{background:#10283b}
:fullscreen nav{opacity:0;transition:opacity .18s}
:fullscreen nav:hover,:fullscreen nav:focus-within,:fullscreen nav.running{opacity:1}
@media (max-height:540px){button{font-size:9px;padding:2px 5px}nav{bottom:0}}

"""
SCRIPT="""
for(const el of document.querySelectorAll('.formula')){
 katex.render(el.textContent,el,{displayMode:true,throwOnError:true,trust:false,strict:'error'});
}
async function full(){
 if(document.fullscreenElement)await document.exitFullscreen();
 else try{await document.documentElement.requestFullscreen()}catch{document.getElementById('clock').textContent='F11'}
}
"""
