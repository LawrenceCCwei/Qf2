"""Post-plan diagnostics. Frozen policies and no parameter selection."""
import numpy as np
import pandas as pd
from inputs import CAP,bt,sb,MARKETS


def rescue_value(engine,idx,b,a):
    original=b[b.strategy=='P'].reset_index(drop=True)
    rows=[]
    for event in a[a.rescued].itertuples():
        i=MARKETS.index(event.market)
        alt=engine.run(idx,['P'],veto=('P',event.day,i)).reset_index(drop=True)
        j=event.day-idx[0]+1
        np.testing.assert_allclose(alt.net_pnl[:j],original.net_pnl[:j],atol=1e-7)
        other=[col for col in sb.POSITION if col!=sb.POSITION[i]]
        cross=(original[other].iloc[j]!=alt[other].iloc[j]).any()
        same_change=alt[sb.POSITION[i]].iloc[j]!=original[sb.POSITION[i]].iloc[j]
        assert same_change==event.filled_rescue
        diff=(original.net_pnl-alt.net_pnl)*100/CAP
        unequal=(original[sb.POSITION]!=alt[sb.POSITION]).any(axis=1)
        equal=np.flatnonzero(~unequal.to_numpy()[j:])
        end=j+int(equal[0])
        assert not unequal.iloc[end:].any()
        rows.append(dict(date=event.date,market=event.market,fill_date=event.fill_date,
            own_change=same_change,cross_change=cross,
            differences=','.join(str(int(v)) for v in (original[sb.POSITION].iloc[j]-alt[sb.POSITION].iloc[j])),
            fill=event.next_fill,delta_usd=event.delta,full_delta=event.full_delta,
            rejoin=alt.date.iloc[end],days=end-j,first_two_closes_pp=diff.iloc[j:j+2].sum(),
            net_effect_pp=diff.sum(),cost_diff_pp=(original.trading_cost-alt.trading_cost).sum()*100/CAP,
            es_effect_pp=sb.empirical_es95_pct(original.net_pnl.values/CAP)-sb.empirical_es95_pct(alt.net_pnl.values/CAP)))
    return pd.DataFrame(rows)


def es_attribution(b):
    # Contributions use each policy's own worst dates and equal split at ties.
    rows=[]
    for k,g in b.groupby('strategy'):
        tail=len(g)/20
        cutoff=np.sort(g.net_pnl.values)[int(tail)]
        less=g.net_pnl<cutoff
        same=g.net_pnl==cutoff
        w=(less.astype(float)+same*(tail-less.sum())/same.sum())/tail
        assert np.isclose(w.sum(),1)
        contribution=0.
        for m in MARKETS:
            v=(g['cost_'+m]-g['gross_pnl_'+m])*100/CAP*w
            contribution+=v.sum()
            for date,value in zip(g.date[w>0],v[w>0]):
                if value!=0:
                    rows.append(dict(strategy=k,market=m,date=date,contribution_pp=value))
        assert np.isclose(contribution,sb.empirical_es95_pct(g.net_pnl.values/CAP))
    return pd.DataFrame(rows)


def stable_policy(d,idx,engine,f,b):
    # Volatility score is monotone in vol20 within a market if its fitted slope is positive.
    # Evaluate a true non-ML baseline and a frozen 11-feature classifier on the same dates.
    from inputs import rolling_threshold
    extra=[]
    for label,col in [('rawVol','vol20'),('base11','base')]:
        flags=engine.flags['V'].copy()
        for _,g in f.groupby('market'):
            z=g[col].where(g.usable)
            limit,_=rolling_threshold(z,g.part,252)
            flags[g.day,g.i]=z>=limit
        engine.flags[label]=flags
        score_diff=np.count_nonzero(flags[idx]!=engine.flags['V'][idx])
        new=engine.run(idx,[label])
        ref=b[b.strategy=='V']
        pos_diff=(new[sb.POSITION].values!=ref[sb.POSITION].values).any(1).sum()
        stats=sb.summary(new).reset_index()
        extra.append(stats.assign(alert_diff_vs_V=score_diff,position_days_diff_vs_V=pos_diff))
    return pd.concat(extra,ignore_index=True)


def first_vs_full(engine,idx):
    # Re-evaluate the whole candidate for one market in the same background portfolio.
    previous=engine.sc
    class Full:
        def assess(self,*args):
            x=previous.assess(*args)
            x['delta']=x['full_delta']
            return x
    try:
        engine.sc=Full()
        full=engine.run(idx,['P','V'])
    finally:
        engine.sc=previous
    return sb.summary(full).reset_index()


def event_breakdown(f,idx,engine,book):
    rows=[]
    for label,mask in [('all',np.ones(len(f),bool)),('entry',f.entry)]:
        sample=f[f.dollar_event.notna()&mask].copy()
        sample['consensus']=np.select([sample.alert_P&sample.alert_V,sample.alert_P,sample.alert_V],
                                      ['both','P_only','V_only'],default='none')
        for key,g in sample.groupby('consensus'):
            rows.append(dict(scope=label,alert=key,n=len(g),events=g.dollar_event.sum(),
                             rate=g.dollar_event.mean(),avg_usd=g.loss_usd.mean(),median_usd=g.loss_usd.median()))
    return pd.DataFrame(rows)


def followup(d,idx,engine,f,raw,tables):
    b=tables['ledger']
    return dict(rescue_value=rescue_value(engine,idx,b,tables['scenario_audit']),
        es_attribution=es_attribution(b),benchmark_check=stable_policy(d,idx,engine,raw,b),
        full_candidate=first_vs_full(engine,idx),disagreements=event_breakdown(f,idx,engine,b))
