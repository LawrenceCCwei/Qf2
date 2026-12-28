"""Post hoc timing diagnostic. Shift pass sequences on available positive-K dates."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'v1.8.8'))
import signal_backtest as sb


def run():
    bt=sb.bt
    d=bt.prepare_data()
    dates=d['test_idx']
    q=pd.read_csv(sb.OUT/'forecasts.csv')
    signed=np.zeros_like(d['close'],dtype=int)
    gate=np.zeros_like(signed,dtype=bool)
    pools=[]
    for i,m in enumerate(bt.MARKETS):
        z=q[q.market==m].sort_values('date')
        assert list(z.date)==list(d['calendar'][dates].strftime('%Y-%m-%d'))
        signed[dates,i]=np.sign(z.base)*z.K
        gate[dates,i]=z.ml_pass.to_numpy()
        for year in (2024,2025,2026):
            ok=(z.date.str[:4]==str(year)) & z.eligible & (z.K>0) & z.probability.notna()
            ix=dates[:-2][ok.to_numpy()[:-2]]
            pools.append((i,ix))
    rng=np.random.default_rng(bt.SEED)
    tables=[]
    for k in range(10):
        policies={}
        for j in range(30):
            num=30*k+j
            shifted=gate.copy()
            if num:
                for i,ix in pools:
                    if len(ix):
                        shifted[ix,i]=np.roll(gate[ix,i],rng.integers(len(ix)))
                        assert shifted[ix,i].sum()==gate[ix,i].sum()
            policies[num]=lambda t,h,g=shifted:sb.gated_position(np.sign(signed[t]),abs(signed[t]),h,g[t])
        ledger=sb.simulate(d,dates,policies,final=True)
        if not k:
            saved=pd.read_csv(sb.OUT/'ledger.csv')
            np.testing.assert_allclose(ledger[ledger.strategy==0].net_pnl,
                                       saved[saved.strategy=='ML'].net_pnl,atol=1e-8)
        tables.append(sb.summary(ledger))
    out=pd.concat(tables).rename_axis('shift')
    out.to_csv(ROOT/'results/shift.csv')
    print(out.iloc[1:].describe().round(4).to_string())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
