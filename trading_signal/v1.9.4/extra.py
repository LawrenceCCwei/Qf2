"""Two-sided risk targeting and separate three-micro episodes."""
import pandas as pd
import numpy as np
from study import prev,bt,sb,ROOT,OUT,DATA,Engine,Scenarios,CORE,thresholds,replay,threadpool_limits,PERIODS,micro,budget


def blocks(d,idx):
    quotes={}
    for name in ['MNQ','MGC','MCL']:
        f=pd.read_csv(next(DATA.glob(name+'_daily*.csv')))
        f.index=f.datetime.str[:10]
        assert f.index.is_unique and (f.high>=f.low).all()
        quotes[name]=f.reindex(d['calendar'][idx].strftime('%Y-%m-%d'))
    valid=np.logical_and.reduce([(q.close.notna()&(q.volume>0)).values for q in quotes.values()])
    valid &= d['eligible'][idx].all(axis=1)
    a=idx[valid]
    segments=[s for s in np.split(a,np.where(np.diff(a)>1)[0]+1) if len(s)>=3]
    info=[]
    for n,s in enumerate(segments):
        info.append(dict(segment=n,first=d['calendar'][s[0]],last=d['calendar'][s[-1]],days=len(s)))
    pd.DataFrame(info).to_csv(OUT/'segments.csv',index=False)
    dd={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in d.items()}
    for i,q in enumerate(quotes.values()):
        dd['mark'][a,i]=dd['close'][a,i]=q.close.values[valid]
        dd['eligible'][a,i]=True
    # Original risk inputs are intentionally frozen to isolate quote effects.
    return dd,segments


def run(d,period):
    a,parts,f,_,_=replay(d,period)
    f=thresholds(f)
    idx=parts['test']
    target=a*.775*10
    dd=dict(d,dollar_changes=d['dollar_changes']/10,cov=d['cov']/100,floor=d['floor']/10)
    orig=bt.MULT
    try:
        bt.MULT=orig/10
        goal=pd.read_csv(OUT/f'{period}_budget.csv').goal.iloc[0]
        source=pd.read_csv(OUT/f'{period}_signals.csv')
        old=pd.read_csv(ROOT.parent/'v1.9.3/results/signals.csv')
        old=old[(old.period==period)&(old.unit==.1)]
        assert np.array_equal(old[['date','market']].values,source[['date','market']].values)
        def setup(data,x):
            eng=Engine(data,x,f,Scenarios(data),pd.DataFrame(dict(enabled=[False]*3,p80=[0.]*3)))
            for k in CORE[1:]:
                flag=np.zeros_like(x,dtype=bool)
                flag[old.day,old.i]=old['flag_'+k] if k in ['V','State'] else source['alert_'+k]
                eng.flags[k]=flag
            return eng
        real,_=micro(dd,idx)
        rows=[]
        for case,data in [('proxy3',dd),('micro2',real),('mixed3',real)]:
            x=target.copy()
            if case=='micro2': x[:,2]=0
            _,log=budget(data,x,idx,goal)
            ratio=np.minimum(1/.775,goal/np.maximum(log.raw_risk.values,1e-9))
            x[idx]*=ratio[:,None]
            assert (abs(x)<=abs(a)*10+1e-7).all()
            b,_,_=setup(data,x).run(idx,CORE,detail=True)
            rows.append(b.assign(case=case,sizing='balanced'))
        pd.concat(rows).to_csv(OUT/f'{period}_balanced.csv',index=False)
        if period!='main': return
        tape,segments=blocks(dd,idx)
        books=[]
        for case,data in [('matched_proxy',dd),('micro3',tape)]:
            eng=setup(data,target)
            for n,s in enumerate(segments):
                b,_,_=eng.run(s,CORE,detail=True)
                books.append(b.assign(case=case,segment=n))
        book=pd.concat(books)
        book.to_csv(OUT/'episodes.csv',index=False)
        rows=[]
        for (case,k),b in book.groupby(['case','strategy']):
            pnl=b.net_pnl.values/bt.CAPITAL
            rows.append(dict(case=case,strategy=k,n=len(pnl),segments=len(segments),
                 net_pct=100*pnl.sum(),es95_pct=sb.empirical_es95_pct(pnl),cost_pct=100*b.trading_cost.sum()/bt.CAPITAL,
                 risk_pct=100*b.prior_cov_risk.mean(),changes=(b.traded_notional>0).sum()))
        print(pd.DataFrame(rows).round(4))
        pd.DataFrame(rows).to_csv(OUT/'episodes_summary.csv',index=False)
    finally: bt.MULT=orig


if __name__=='__main__':
    with threadpool_limits(limits=1):
        data=bt.prepare_data()
        for period in PERIODS: run(data,period)
