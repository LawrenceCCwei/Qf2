"""Evaluate a one-day veto at each feasible Q opportunity, then resume Q.
These are overlapping local counterfactuals. Never sum them into a strategy.
"""
import numpy as np
import pandas as pd
from inputs import sb,CAP,MARKETS


def intervention(d,idx,eng,tables):
    signals=tables['signals']
    b=tables['ledger']
    ref=b[b.strategy=='Q'].reset_index(drop=True)
    orders=tables['orders']
    obs=orders[(orders.strategy=='Q')&orders.increase]
    opportunities=signals[signals.entry].merge(obs[['market','day','held','target','next_fill','filled_increase']],
                                              on=['market','day'],validate='1:1')
    assert len(opportunities)==len(obs)
    rows=[]
    # In Q, future proposals are independent of holdings, so both paths
    # must rejoin once all markets can trade the same targets again.
    for row in opportunities.itertuples():
        i=MARKETS.index(row.market)
        t=row.day
        h=ref.loc[t-idx[0],sb.POSITION].to_numpy(dtype=int)
        sign=int(np.sign(eng.target[t,i]))
        assert sign==row.side
        delta=eng.sc.assess(t,h,i,sign,int(abs(eng.target[t,i])))['delta']
        proposal=eng.target[t].copy()
        proposal[i]=sign*max(0,h[i]*sign)
        def veto(day,current):
            if day==t:
                np.testing.assert_array_equal(current,h)
                return proposal
            return eng.target[day]
        alt=sb.simulate(d,idx,{'test':veto},final=True)
        j=t-idx[0]+1
        diff=alt.net_pnl-ref.net_pnl
        changed=(alt[sb.POSITION]!=ref[sb.POSITION]).any(axis=1)
        end=j+int(np.flatnonzero(~changed.to_numpy()[j:])[0])
        assert not changed.iloc[end:].any() and not changed.iloc[:j].any()
        assert np.allclose(diff.iloc[:j],0) and np.allclose(diff.iloc[end+1:],0)
        rows.append(dict(day=t,date=row.date,market=row.market,side=sign,delta=delta,
            label=row.dollar_event,high=row.high,against=row.against,
            filled=row.filled_increase,changed=changed.iloc[j],
            cross_change=any(alt[c][j]!=ref[c][j] for c in sb.POSITION if c!=sb.POSITION[i]),
            days=end-j,net_saved_usd=diff.sum(),cost_saved_usd=(ref.trading_cost-alt.trading_cost).sum(),
            es_saved_pp=sb.empirical_es95_pct(ref.net_pnl.values/CAP)-sb.empirical_es95_pct(alt.net_pnl.values/CAP),
            P=bool(row.alert_P and delta>0),V=bool(row.alert_V and delta>0),usable=row.usable))
    z=pd.DataFrame(rows)
    z['group']=np.select([z.P&z.V,z.P,z.V,~z.usable],['both','P_only','V_only','unknown'],default='neither')
    counts=[]
    for label,g in z.groupby('group'):
        v=g[g.changed]
        counts.append(dict(group=label,n=len(g),dates=g.day.nunique(),material=len(v),filled=g.filled.sum(),
            cross=g.cross_change.sum(),gains=(v.net_saved_usd>0).sum(),mean_saved_usd=v.net_saved_usd.mean(),
            median_saved_usd=v.net_saved_usd.median(),es_reduced=(v.es_saved_pp>1e-10).sum(),
            es_worse=(v.es_saved_pp< -1e-10).sum(),event_n=g.label.notna().sum(),events=g.label.sum()))
    missed=z[(z.group=='neither')&z.label.notna()].groupby(['market','high','against']).agg(
        opportunities=('day','size'),events=('label','sum')).reset_index()
    return dict(interventions=z,intervention_groups=pd.DataFrame(counts),missed=missed)
