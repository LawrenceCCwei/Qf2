"""Verify a clean repeat and compare errors on common dates."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
out=root/'results'
clean=root/'work/clean'
def hashes(p):
    return {x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted(p.iterdir()) if x.is_file()}
files=hashes(out)
assert files==hashes(clean)
summary=pd.read_csv(out/'summary.csv')
comparison=[]
for tag in ['main','history']:
    def get(key):return pd.read_csv(out/(tag+'_'+key+'.csv'))
    r=get('selection').iloc[1:]
    base=r[r.alpha=='0.1'].iloc[0]
    eligible=r[(r.mae<base.mae)&(r.rmse<=base.rmse)]
    assert r.loc[r.selected,'alpha'].iloc[0]==(base.alpha if eligible.empty else eligible.sort_values('mae').alpha.iloc[0])
    f=get('signals')
    for _,z in f.groupby('market'):
        for name in ['original','selected']:
            v=z[name].values
            for t in range(252,len(v)):
                a=v[t-252:t]
                if np.isfinite(a).sum()>=15:
                    assert abs(z['cut_'+name].values[t]-np.nanquantile(a,.8))<1e-7
    for name,g in get('ledger').groupby('strategy'):
        row=summary[(summary.period==tag)&(summary.strategy==name)&(summary.scenario=='5bps')].iloc[0]
        x=(g.gross_pnl-g.trading_cost).to_numpy()/1e4
        loss=-np.sort(x)
        k,r=divmod(len(loss),20)
        es=(loss[:k].sum()+loss[k]*r/20)/(k+r/20)
        np.testing.assert_allclose([x.sum(),es,x.mean()/x.std(ddof=1)*np.sqrt(252)],[row.net,row.es,row.sr],atol=1e-10,rtol=0)
    h=get('observations').query("part=='test'")
    top=h[(h.alpha=='Chosen')&h['rank'].notna()].date.unique()
    for name,z in h.groupby('alpha'):
        for group,df in [('same_exclusions',z[~z.date.isin(top)]),*z.groupby('market')]:
            comparison.append(dict(period=tag,model=name,group=group,n=len(df),mae=df.ae.mean(),rmse=np.sqrt((df.ae**2).mean())))
pd.DataFrame(comparison).to_csv(root/'error_attribution.csv',index=False)
(root/'verification.json').write_text(json.dumps(files,indent=2),encoding='utf8')
print('Identical files:',len(files))
print(pd.DataFrame(comparison).round(2).to_string(index=False))
