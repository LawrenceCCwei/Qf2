"""Independent reconciliation, paired resampling and execution-cost sensitivity."""
from prices import ROOT
import numpy as np
import pandas as pd
import hashlib,json
out=ROOT/'results'
def read(file): return pd.read_csv(out/(file+'.csv'))
def es(x):
    n=x.shape[-1]
    w=np.clip(n*.05-np.arange(n),0,1)
    return -(np.sort(x,axis=-1)*w).sum(axis=-1)/w.sum()

metrics=[]
comparisons=[]
for period,n in [('main',731),('history',1007)]:
    b=pd.concat([read(period+'_ledger'),read(period+'_balanced')])
    goal=read(period+'_budget').goal.iloc[0]
    for (case,sizing,k),g in b.groupby(['case','sizing','strategy']):
        assert g.date.is_unique and len(g)==n and g.date.is_monotonic_increasing
        pos=g[['position_'+m for m in ['NQ','GC','CL']]].values
        assert (pos[[0,-1]]==0).all() and (np.trunc(pos)==pos).all()
        if case.endswith('2'): assert not pos[:,2].any()
        np.testing.assert_allclose(g.net_pnl,g.gross_pnl-g.trading_cost,atol=1e-7)
        np.testing.assert_allclose(g.trading_cost,g.traded_notional*.0005,atol=1e-7)
        x=g.net_pnl.values/10000
        metrics.append(dict(period=period,case=case,sizing=sizing,strategy=k,
            risk=g.prior_cov_risk.mean()*100,risk_mae=(g.prior_cov_risk*100-goal).abs().mean(),
            es=es(x),sr=x.mean()/x.std(ddof=1)*np.sqrt(252),net=x.sum(),
            net_10bps=x.sum()-g.trading_cost.sum()/10000,flat=(pos==0).all(axis=1).sum()))
    for case in ['micro2','proxy3','mixed3']:
        frame=b[b.case==case].pivot(index='date',columns=['sizing','strategy'],values='net_pnl')/10000
        pairs=[(('fixed',k),('fixed','Tstate')) for k in ['Amount4','Amount10','Tplus']]
        pairs += [((z,'Tstate'),('fixed','Tstate')) for z in ['dynamic','balanced']]
        if case!='mixed3':
            pairs+=[(('fixed',k),('fixed','Tstate')) for k in ['add_ES','add_SD','add_Market','only_adverse_share']]
        rng=np.random.default_rng(20261202)
        keys=list(dict.fromkeys([x for pair in pairs for x in pair]))
        pnl=frame[keys].values.T
        samples=[]
        for _ in range(100):
            ids=(rng.integers(n,size=(100,(n+19)//20,1))+np.arange(20)).reshape(100,-1)[:,:n]%n
            x=pnl[:,ids]
            samples.append(np.stack([es(x),x.mean(-1)/x.std(axis=-1,ddof=1)*np.sqrt(252)]))
        s=np.concatenate(samples,axis=-1)
        for l,r in pairs:
            delta=s[:,keys.index(l)]-s[:,keys.index(r)]
            for key,v in zip(['es','sr'],delta):
                lo,hi=np.quantile(v,[.025,.975])
                comparisons.append(dict(period=period,case=case,sizing=l[0],strategy=l[1],reference='fixed Tstate',metric=key,lo=lo,hi=hi))
    z=read(period+'_signals')
    for row in read(period+'_scores').itertuples():
        sub=z.dropna(subset=['prediction_'+row.strategy,'excess_delta'])
        assert len(sub)==row.n and sub.entry.all()
        if row.strategy.startswith('Amount'):
            np.testing.assert_allclose(row.mae,(sub['prediction_'+row.strategy]-sub.excess_delta.clip(lower=0)).abs().mean())
        else:
            np.testing.assert_allclose(row.brier,((sub['prediction_'+row.strategy]-sub['tail'])**2).mean())
episodes=read('episodes')
for (_,_,_),g in episodes.groupby(['case','segment','strategy']):
    assert not g.filter(regex='^position_').iloc[[0,-1]].to_numpy().any()
    assert g.date.is_unique
pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
pd.DataFrame(comparisons).to_csv(out/'intervals.csv',index=False)
files=[*ROOT.glob('*.py'),*(ROOT/'data').glob('*'),*out.glob('*.csv')]
(out/'audit.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
print('Verified',len(metrics),'ledgers and',len(comparisons),'paired intervals')
