"""Read-back checks for the stored experiments."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent/'results'
def read(name): return pd.read_csv(root/(name+'.csv'))
s=read('summary')
b=read('ledger')
f=read('signals')
a=read('scores')
m=read('match')
ci=read('intervals')
checks=[]
for (p,u),g in b.groupby(['period','unit']):
    q=s[(s.period==p)&(s.unit==u)&(s.year=='all')].set_index('strategy')
    z=f[(f.period==p)&(f.unit==u)]
    r=m[(m.period==p)&(m.unit==u)]
    assert r.selected.sum()==1 and (r.risk-r.goal).abs().idxmin()==r[r.selected].index[0]
    assert len(q)==6 and not z.duplicated(['market','date']).any()
    for name,x in g.groupby('strategy'):
        assert len(x)==(731 if p=='main' else 1007) and x.date.is_unique
        loss=-x.net_pnl.to_numpy()/10000
        w=np.clip(len(x)*.05-np.arange(len(x)),0,1)
        np.testing.assert_allclose(np.average(np.sort(loss)[::-1],weights=w),q.loc[name,'es95_pct'])
        np.testing.assert_allclose(-loss.sum(),q.loc[name,'net_pct'])
        if name=='Q': continue
        lab='tail' if name.startswith('T') else 'dollar_event'
        v=z.dropna(subset=[lab,'score_'+name])
        score=a[(a.period==p)&(a.unit==u)&(a.strategy==name)].iloc[0]
        assert score.test_n==len(v) and score.events==v[lab].sum()
        np.testing.assert_allclose(score.brier,((v[lab]-v['score_'+name])**2).mean())
        if lab=='tail':
            assert v.entry.all() and not z.loc[~z.entry,'flag_'+name].any()
            np.testing.assert_array_equal(v[lab],v.excess_delta>0)
        for _,y in z.groupby('market'):
            past=y['score_'+name].shift().rolling(252,min_periods=15 if lab=='tail' else 126).quantile(.8)
            use=(np.arange(len(y))>=252)&past.notna()
            np.testing.assert_allclose(past[use],y.loc[use,'threshold_'+name],atol=1e-12)
    for pair,x in ci[(ci.period==p)&(ci.unit==u)].groupby('pair'):
        l,h=pair.split('-')
        diff=q.loc[l,'risk_pct']-q.loc[h,'risk_pct']
        t=x.set_index('metric')
        for key,field in [('ES95','es95_pct'),('Sharpe','net_sharpe')]:
            np.testing.assert_allclose(t.loc[key,'delta'],q.loc[l,field]-q.loc[h,field],atol=1e-10)
        checks.append(dict(period=p,unit=u,pair=pair,risk_diff=diff,matched=abs(diff)<=.25,
            es=t.loc['ES95','delta'],sr=t.loc['Sharpe','delta'],
            strong=abs(diff)<=.25 and t.loc['ES95','hi']<0 and t.loc['Sharpe','lo']>=0))
pd.DataFrame(checks).to_csv(root/'checks.csv',index=False)
print(pd.DataFrame(checks).round(5).to_string(index=False))
