"""Execution stress only. Freeze daily desired positions, enforce realized
volume capacity ex post. No future volume is used for forecasts or targets.
"""
from prices import DATA,ROOT
import pandas as pd
import numpy as np
out=ROOT/'results'
tape=pd.read_csv(DATA/'daily.csv')
rows=[]
for tag in ['main','history','episodes']:
    episode=tag=='episodes'
    if episode:
        b=pd.read_csv(out/'episodes.csv').query("case=='micro3'")
    else:
        b=pd.read_csv(out/f'{tag}_ledger.csv').query("case=='micro2' and sizing=='fixed'")
        b['segment']=0
    symbols=['MNQ','MGC','MCL'] if episode else ['MNQ','MGC']
    frames=[]
    for m in symbols:
        if episode:
            f=pd.read_csv(next(DATA.glob(m+'_daily*.csv')))
            f.index=f.datetime.str[:10]
        else: f=tape[tape.symbol==m].set_index('date')
        frames.append(f)
    for name,group in b.groupby('strategy'):
        x=group[['position_'+m[1:] for m in symbols]].values
        px=np.column_stack([f.close.reindex(group.date).values for f in frames])*np.array([2,10,100])[:len(symbols)]
        vol=np.column_stack([f.volume.reindex(group.date).fillna(0).values for f in frames])
        assert np.isfinite(px).all()
        starts=group.segment.ne(group.segment.shift()).values
        ends=group.segment.ne(group.segment.shift(-1)).values
        change=np.diff(x,axis=0,prepend=np.zeros_like(x[:1]))
        for pct in [None,.1,.01]:
            pos=np.zeros(len(symbols))
            pnl=[];pending=0;partial=0;fee=0
            for j in range(len(group)):
                if starts[j]: pos[:]=0
                gross=0 if starts[j] else pos@(px[j]-px[j-1])
                need=x[j]-pos
                qty=need if pct is None else np.sign(need)*np.minimum(abs(need),np.floor(vol[j]*pct))
                partial+=np.count_nonzero(qty!=need)
                cost=abs(qty)@px[j]*.0005
                pos+=qty
                if ends[j]: pending+=abs(pos).sum()
                fee+=cost
                pnl.append(gross-cost)
            if pct is None:
                np.testing.assert_allclose(np.array(pnl),
                    group.gross_pnl.values-(abs(change)*px).sum(1)*.0005,atol=1e-5)
            y=np.array(pnl)/10000
            w=np.clip(len(y)*.05-np.arange(len(y)),0,1)
            rows.append(dict(period=tag,strategy=name,capacity=pct or 'unrestricted',n=len(y),
                over_volume=(abs(change)>vol).sum(),partial_market_days=partial,terminal_open_units=pending,
                cost_pct=fee/10000,net_pct=y.sum(),es95_pct=-np.average(np.sort(y),weights=w),
                sr=y.mean()/y.std(ddof=1)*np.sqrt(252)))
a=pd.DataFrame(rows)
a.to_csv(out/'liquidity.csv',index=False)
print(a[a.strategy.isin(['Tstate','Amount4','V'])].round(4).to_string(index=False))
