"""Frozen position replay and paired strategy comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
import signal_backtest as sb

OUT=Path(__file__).resolve().parent/'results'
bt=sb.bt


def evaluate(d,dec,batches):
    test=d['test_idx']
    saved=pd.read_csv(sb.OUT/'ledger.csv')
    q=dec[dec.strategy==sb.PURE]
    signed=np.zeros_like(d['close'],dtype=int)
    available=np.zeros_like(signed,dtype=bool)
    for i,m in enumerate(bt.MARKETS):
        s=q[q.market==m].sort_values('date')
        assert list(s.date)==list(d['calendar'][test[:-1]].strftime('%Y-%m-%d'))
        signed[test[:-1],i]=np.sign(s.base)*s.K
        available[test[:-1],i]=s.probability.notna()
    sim=sb.simulate(d,test,{sb.PURE:lambda t,h:signed[t],
        'Available':lambda t,h:sb.gated_position(np.sign(signed[t]),abs(signed[t]),h,available[t])},final=True)
    np.testing.assert_allclose(sim[sim.strategy==sb.PURE].net_pnl,saved[saved.strategy==sb.PURE].net_pnl,atol=1e-8)
    extra=sim[sim.strategy=='Available']
    extra.to_csv(OUT/'available_ledger.csv',index=False)
    old=pd.read_csv(sb.BASE/'results/ledger.csv')
    old=old[(old.scenario=='Three markets, 10%')&(old.strategy=='ML Q95')].copy()
    old['strategy']='v186'
    ledger=pd.concat([saved,extra,old],ignore_index=True)
    stats=sb.summary(ledger)
    stats['risk_gap_pp']=stats.risk_pct.loc['ML']-stats.risk_pct
    stats['gross_pct']=stats.net_pct+stats.cost_pct
    stats['ex_post_scale']=stats.risk_pct.loc['ML']/stats.risk_pct
    stats['scaled_es_pct']=stats.ex_post_scale*stats.es95_pct
    stats['scaled_net_pct']=stats.ex_post_scale*stats.net_pct
    stats.to_csv(OUT/'strategies.csv')
    rows=[]
    for (y,k),g in ledger.groupby([ledger.date.str[:4],'strategy']):
        r=g.net_pnl.to_numpy()/bt.CAPITAL
        row=dict(year=y,strategy=k,days=len(r),net_pct=r.sum()*100,
                 cost_pct=g.trading_cost.sum()*100/bt.CAPITAL,
                 risk_pct=g.prior_cov_risk.mean()*100,
                 sharpe=r.mean()/r.std(ddof=1)*np.sqrt(252),es95_pct=sb.empirical_es95_pct(r))
        for m in bt.MARKETS:
            row[m]=(g['gross_pnl_'+m]-g['cost_'+m]).sum()*100/bt.CAPITAL
        assert np.isclose(sum(row[m] for m in bt.MARKETS),row['net_pct'])
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'attribution.csv',index=False)
    r=ledger.pivot(index='date',columns='strategy',values='net_pnl')
    r=r[['ML']+[k for k in r if k!='ML']]
    assert r.shape==(731,6) and r.notna().all().all()
    def delta(x):
        a=np.stack([np.sqrt(252)*x.mean(-1)/x.std(-1,ddof=1),sb.empirical_es95_pct(x),
                    100*x.sum(-1)])
        return a[:,:1]-a[:,1:]
    arr=r.to_numpy().T/bt.CAPITAL
    point=delta(arr)
    rows=[]
    for b in [20,40]:
        draws=np.concatenate([delta(arr[:,idx]) for idx in batches(len(r),b)],axis=-1)
        lo,hi=np.quantile(draws,[.025,.975],axis=-1)
        for j,k in enumerate(r.columns[1:]):
            for i,metric in enumerate(['sharpe','es95_pp','net_pp']):
                rows.append(dict(ref=k,metric=metric,block=b,delta=point[i,j],lo=lo[i,j],hi=hi[i,j]))
    pd.DataFrame(rows).to_csv(OUT/'strategy_intervals.csv',index=False)
