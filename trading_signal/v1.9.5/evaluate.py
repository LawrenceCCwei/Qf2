import numpy as np
import pandas as pd
from pathlib import Path
from prices import DATA

def es(x):
    n=x.shape[-1]
    w=np.clip(.05*n-np.arange(n),0,1)
    return -(np.sort(x,axis=-1)*w).sum(-1)/w.sum()

def sr(x):
    return np.sqrt(252)*x.mean(-1)/x.std(axis=-1,ddof=1)

def evaluate(out):
    stats=[];diff=[];ci=[];worst=[]
    daily=pd.read_csv(DATA/'daily.csv')
    for tag in ['main','history','episodes']:
        short=tag=='episodes'
        b=pd.read_csv(out/('episodes.csv' if short else tag+'_ledger.csv'))
        if not short:
            b['segment']=0
            sig=pd.read_csv(out/f'{tag}_signals.csv')
            orders=pd.read_csv(out/f'{tag}_orders.csv')
            old=orders[orders.strategy=='Amount4'].set_index(['date','market'])
            new=orders[orders.strategy=='Chosen'].set_index(['date','market']).loc[old.index]
            diff.append(dict(period=tag,forecast_change=((sig.original-sig.selected).abs()>1e-8).sum(),
                alerts_changed=(sig.flag_original!=sig.flag_selected).sum(),
                active_changes=((sig.market!='CL')&(sig.flag_original!=sig.flag_selected)).sum(),
                targets_changed=(old.target!=new.target).sum(),fills_changed=(old.next_fill!=new.next_fill).sum(),
                holding_days=(old.held!=new.held).groupby(level=0).any().sum()))
        symbols=['MNQ','MGC','MCL'] if short else ['MNQ','MGC']
        tapes=[]
        for m in symbols:
            if short:
                q=pd.read_csv(next(DATA.glob(m+'_daily*.csv')))
                q.index=q.datetime.str[:10]
            else:q=daily[daily.symbol==m].set_index('date')
            tapes.append(q)
        for name,h in b.groupby('strategy'):
            assert h.date.is_unique
            np.testing.assert_allclose(h.gross_pnl-h.trading_cost,h.net_pnl,atol=1e-6)
            x=h[['position_'+m[1:] for m in symbols]].values
            px=np.column_stack([q.close.reindex(h.date).values for q in tapes])*np.array([2,10,100])[:len(symbols)]
            vol=np.column_stack([q.volume.reindex(h.date).fillna(0).values for q in tapes])
            start=h.segment.ne(h.segment.shift()).values
            end=h.segment.ne(h.segment.shift(-1)).values
            assert not x[start|end].any() and (np.trunc(x)==x).all()
            worst.append(h.nsmallest(3,'net_pnl').assign(period=tag))
            for scenario,cap in [('5bps',None),('10bps',None),('10pct',.1),('1pct',.01)]:
                pos=np.zeros(len(symbols));pending=0;partial=0;fees=[];gross=[];flat=0
                for j in range(len(h)):
                    if start[j]:pos[:]=0
                    gross.append(0 if start[j] else pos@(px[j]-px[j-1]))
                    need=x[j]-pos
                    qty=need if cap is None else np.sign(need)*np.minimum(abs(need),np.floor(vol[j]*cap))
                    partial+=np.count_nonzero(qty!=need)
                    pos+=qty
                    fees.append(abs(qty)@px[j]*.0005)
                    flat+=int(not pos.any())
                    if end[j]: pending+=abs(pos).sum()
                if cap is None:
                    np.testing.assert_allclose(gross,h.gross_pnl,atol=1e-6)
                    fees=h.trading_cost.values*(2 if scenario=='10bps' else 1)
                pnl=(np.asarray(gross)-fees)/10000
                if scenario=='5bps':np.testing.assert_allclose(pnl,h.net_pnl/10000,atol=1e-10)
                stats.append(dict(period=tag,strategy=name,scenario=scenario,n=len(h),partial=partial,
                    remaining=pending,flat=flat,risk=100*h.prior_cov_risk.mean() if cap is None else np.nan,
                    cost=sum(fees)/10000,net=pnl.sum(),es=es(pnl),sr=sr(pnl) if not short else np.nan))
        if not short:
            pnl=b.pivot(index='date',columns='strategy',values='net_pnl')[['Chosen','Amount4']].values.T/10000
            rng=np.random.default_rng(20261202)
            n=pnl.shape[1]
            samples=[]
            for _ in range(100):
                ids=(rng.integers(n,size=(100,(n+19)//20,1))+np.arange(20)).reshape(100,-1)[:,:n]%n
                a=pnl[:,ids]
                z=np.stack([es(a),sr(a)])
                samples.append(z[:,0]-z[:,1])
            for metric,fn,row in zip(['es','sr'],[es,sr],np.hstack(samples)):
                lo,hi=np.quantile(row,[.025,.975])
                ci.append(dict(period=tag,metric=metric,delta=fn(pnl[0])-fn(pnl[1]),lo=lo,hi=hi))
    stats=pd.DataFrame(stats)
    stats.to_csv(out/'summary.csv',index=False)
    pd.DataFrame(diff).to_csv(out/'differences.csv',index=False)
    pd.DataFrame(ci).to_csv(out/'intervals.csv',index=False)
    pd.concat(worst).to_csv(out/'worst_days.csv',index=False)
    ref=pd.read_csv(DATA.parent/'results/liquidity.csv').query("strategy=='Amount4'")
    for r in ref.itertuples():
        key={'unrestricted':'5bps','0.1':'10pct','0.01':'1pct'}[r.capacity]
        a=stats[(stats.period==r.period)&(stats.strategy=='Amount4')&(stats.scenario==key)].iloc[0]
        np.testing.assert_allclose([a.net,a.es,a.partial,a.remaining],[r.net_pct,r.es95_pct,r.partial_market_days,r.terminal_open_units],atol=1e-7,rtol=0)
    print(pd.DataFrame(ci).to_string(index=False))
