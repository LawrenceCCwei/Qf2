"""Offline checks for the v1.8.8 course submission. Uses only the standard library."""
import base64
import csv
import math
import re
import statistics
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
V = ROOT/'trading_signal/v1.8.8'
R = V/'results'


def rows(name):
    with (R/name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, tol=1e-7):
    check(math.isclose(float(x), float(y), rel_tol=0, abs_tol=tol), f'{x} != {y}')


def verify_accounts():
    ledger = rows('ledger.csv')
    summary = {x['strategy']: x for x in rows('summary.csv')}
    accounts = {}
    for name in ['Q95','Fixed','Momentum63','ML']:
        records = [x for x in ledger if x['strategy']==name]
        dates = [x['date'] for x in records]
        check(len(dates)==731 and dates==sorted(set(dates)), name)
        values = [float(x['net_pnl'])/10000 for x in records]
        accounts[name] = dict(zip(dates, values))
        s = summary[name]
        close(sum(values), s['net_pct'])
        close(math.sqrt(252)*statistics.mean(values)/statistics.stdev(values), s['net_sharpe'])
        worst = sorted(values)
        close(-(sum(worst[:36])+.55*worst[36])/36.55, s['es95_pct'])
        close(statistics.mean(float(x['prior_cov_risk']) for x in records)*100, s['risk_pct'])
        check(all(float(x['position_GC'])==0 for x in records if x['date'][:4]=='2026'), 'GC holdings')
    active = [x['date'] for x in ledger if x['strategy']=='ML'
              and any(float(x['position_'+m]) for m in ['NQ','GC','CL'])]
    check(active[-1]=='2026-02-25' and sum(t>active[-1] for t in dates)==190,'last ML position')
    gap = rows('cumulative_gap.csv')
    check([x['date'] for x in gap]==dates and dates[-41]=='2026-09-30','gap dates')
    running = 0
    for x in gap:
        t=x['date']
        running += accounts['ML'][t]-accounts['Momentum63'][t]
        close(running,x['gap_pp'])
    close(running,6.91365,.00001)
    close(gap[-41]['gap_pp'],.044776,.000001)
    for x in rows('last40_pp.csv'):
        group = [r for r in ledger if r['strategy']==x['strategy'] and r['date']>dates[-41]]
        check(len(group)==40,'late period')
        for m in ['NQ','GC','CL']:
            close(sum(float(r['gross_pnl_'+m])-float(r['cost_'+m]) for r in group)/10000,x[m])
    for x in rows('intervals.csv'):
        key = 'es95_pct' if x['metric']=='es95_pp' else 'net_sharpe'
        close(float(summary['ML'][key])-float(summary[x['reference']][key]),x['delta'])
        if key=='es95_pct':
            lo,hi={'Q95':(-.378,-.014),'Fixed':(.012,.491),'Momentum63':(-.353,.016)}[x['reference']]
            close(x['lower'],lo,.0005)
            close(x['upper'],hi,.0005)
    return summary


def verify_signals(summary):
    f = rows('forecasts.csv')
    eligible = [r for r in f if '2026-02-26'<=r['date']<='2026-11-24'
                and r['eligible']=='True' and int(r['K'])>0]
    check([sum(x['market']==m for x in eligible) for m in ['NQ','GC','CL']]==[27,0,75],
          'post-exit candidates')
    check(not any(x['ml_pass']=='True' for x in eligible),'post-exit signal')
    gold = [x for x in f if x['market']=='GC' and x['date'][:4]=='2026']
    check(len(gold)==227 and all(int(x['K'])==0 for x in gold),'gold limit')
    labeled = [(float(x['probability']),int(float(x['label']))) for x in f if x['label'] and x['probability']]
    check(len(labeled)==1989,'sample size')
    wins = [p for p,y in labeled if y]
    losses = [p for p,y in labeled if not y]
    auc = sum((w>l)+.5*(w==l) for w in wins for l in losses)/(len(wins)*len(losses))
    brier = statistics.mean((p-y)**2 for p,y in labeled)
    close(auc,.49189753)
    close(brier,.25172478)
    scores = {x['model']: x for x in rows('../../v1.8.9/results/metrics.csv')
              if (x['scope'],x['h'],x['group'])==('all','1','total')}
    close(auc,scores['calibrated']['auc'])
    close(brier,scores['calibrated']['brier'])
    close(.251815874,scores['pooled']['brier'])
    chosen = {x['year']:float(x['threshold']) for x in rows('selection.csv')}
    close(chosen['2025'],0)
    grid = rows('threshold_grid.csv')
    levels = lambda y: {float(r['threshold']) for r in grid if r['year']==y}
    sweep = rows('threshold_sweep.csv')
    values = {(float(x['threshold_2024']),float(x['threshold_2026'])):float(x['net_sharpe']) for x in sweep}
    check(len(sweep)==len(values)==81 and set(values)=={(a,b) for a in levels('2024') for b in levels('2026')},'cutoff pairs')
    close(values[chosen['2024'],chosen['2026']],summary['ML']['net_sharpe'])
    close(min(values.values()),.38,.005)
    close(max(values.values()),1.27,.005)
    check(sum(x>float(summary['Momentum63']['net_sharpe']) for x in values.values())==57,'threshold sensitivity')


def verify_files():
    for p in ROOT.rglob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
            if ':' not in link:
                check((p.parent/unquote(link.split('#')[0])).exists(),f'{p} -> {link}')
    deck=(V/'presentation/course.html').read_text(encoding='utf8')
    check(deck.count('<section id=')==29,'slide count')
    for file in ['course.html','build.py','mathparts.py']:
        content=(V/'presentation'/file).read_text(encoding='utf8')
        check(not any(tag in content for tag in ('<aside','notes()', '講稿','rehearsal.md')), 'private content in '+file)
    check(deck.count('<div class="formula">') >= 39 and 'katex.render(' in deck, 'math content')
    check('data:font/woff2;base64,' in deck and 'url(fonts/' not in deck, 'offline fonts')
    for img in ['cumulative_gap.png','calibration.png','threshold_sweep.png']:
        check(base64.b64encode((R/img).read_bytes()).decode() in deck,img)
    check('src="http' not in deck and '<link ' not in deck,'external asset')
    for d in ['v1.3','v1.6','v1.7.2','v1.8','v1.8.4','v1.8.6']:
        check((ROOT/'project_reports'/d).is_dir(),d)


if __name__=='__main__':
    verify_signals(verify_accounts())
    verify_files()
    print('PASS: 4 strategies, 731 days, 1,989 labels, 81 pairs, 29 slides and local links.')
