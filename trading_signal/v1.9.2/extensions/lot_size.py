"""Post-plan diagnostic, simulated fractional contracts, not traded products.
Freeze the original Q budget and P/V signals, change execution granularity only.
"""
import sys
from pathlib import Path
import json
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from inputs import ROOT,bt,sb,MARKETS,digest
from risk import Engine,Scenarios

OUT=ROOT/'extensions'
SRC=ROOT/'results'


def calculate(d):
    orders=pd.read_csv(SRC/'orders.csv')
    signals=pd.read_csv(SRC/'signals.csv')
    base=pd.read_csv(SRC/'ledger.csv')
    saved=bt.MULT
    stats=[]
    detail=[]
    for period in ['main','history']:
        rows=orders[(orders.period==period)&(orders.strategy=='Q')]
        f=signals[signals.period==period]
        idx=np.sort(f.day.unique())
        assert len(idx)==idx[-1]-idx[0]+1
        target=np.zeros_like(d['mark'])
        for i,m in enumerate(MARKETS):
            r=rows[rows.market==m]
            for day in r.loc[r.no_notional,'day']:
                assert not np.isfinite(bt.order_notional(d,day)).all()
            valid=r[~r.no_notional]
            target[valid.day,i]=valid.proposed
        limits=pd.DataFrame(dict(enabled=[False]*3,p80=[0.]*3))
        overrides=pd.DataFrame(dict(day=f.day,i=f.i,usable=f.usable,ml=f.ml,vol=f.vol,
                        ml_fixed=f.ml_fixed,ml252=f.ml252,vol252=f.vol252,
                        ml63=f.ml63,vol63=f.vol63,ml126=f.ml126,vol126=f.vol126))
        for units in [1,10]:
            dd=dict(d,dollar_changes=d['dollar_changes']/units,cov=d['cov']/units**2,
                    floor=d['floor']/units)
            try:
                bt.MULT=saved/units
                engine=Engine(dd,target*units,overrides,Scenarios(dd),limits)
                b,o,_=engine.run(idx,['Q','P','V'],detail=True)
                for k,g in b.groupby('strategy'):
                    if units==1:
                        original=base[(base.strategy==k)&(base.period==period)]
                        for c in [*sb.POSITION,'net_pnl','trading_cost','prior_cov_risk']:
                            np.testing.assert_allclose(original[c],g[c],atol=1e-8,rtol=0)
                    parts=[('all',g)]
                    if period=='main': parts.append(('2026',g[g.date>='2026-01-01']))
                    for label,sub in parts:
                        h=sub[sb.POSITION].values
                        flat=(h==0).all(1)
                        run=np.where(flat,np.arange(len(h))-np.maximum.accumulate(
                                     np.where(~flat,np.arange(len(h)),-1)),0)
                        end=run.argmax()
                        row=sb.summary(sub).loc[k]
                        stats.append(dict(period=period,strategy=k,scope=label,unit=1/units,n=len(sub),
                             flat_days=flat.sum(),longest=run.max(),
                             start=sub.date.iloc[end-run.max()+1] if run.max() else '',
                             end=sub.date.iloc[end] if run.max() else '',
                             **{m+'_days':(h[:,i]!=0).sum() for i,m in enumerate(MARKETS)},
                             risk_pct=row.risk_pct,net_pct=row.net_pct,cost_pct=row.cost_pct,
                             es95_pct=row.es95_pct,net_sharpe=row.net_sharpe))
                detail.append(b.assign(unit=1/units,period=period))
            finally:
                bt.MULT=saved
    return pd.DataFrame(stats),pd.concat(detail,ignore_index=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        files=['ledger.csv','signals.csv','orders.csv']
        verified=json.loads((SRC/'verification.json').read_text(encoding='utf8'))['sha256']
        for name in files: assert digest(SRC/name)==verified[name]
        a,b=calculate(bt.prepare_data())
        a.to_csv(OUT/'lot_summary.csv',index=False)
        b.to_csv(OUT/'lot_ledger.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        o=pd.read_csv(SRC/'orders.csv')
        o=o[(o.period=='main')&o.fill_date.between('2026-02-26','2026-07-23')&o.strategy.isin(['Q','P','V'])]
        assert o.fill_date.nunique()==102
        o.to_csv(OUT/'flat_orders.csv',index=False)
        print(a.round(4).to_string(index=False))
