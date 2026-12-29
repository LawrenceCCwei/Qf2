"""Paired inference, state attribution and sensitivity analyses."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss
from inputs import bt,sb,CAP,MODELS,MARKETS,SEED

PAIRS=[('P','V'),('P','S'),('P','R'),('R','F'),('P','Q'),('P','M'),('V','Q')]


def prediction(f):
    rows=[]
    reliability=[]
    for scope,cond in [('all',f.usable),('entry',f.entry),('high',f.high),('normal',~f.high),
                       ('against',f.against==1),('aligned',f.against==0)]:
        sub=f[cond&f.dollar_event.notna()]
        for m,g in [('pooled',sub),*sub.groupby('market')]:
            for k in MODELS:
                p=g[k]
                y=g.dollar_event
                assert p.notna().all()
                rows.append(dict(scope=scope,market=m,model=k,n=len(g),days=g.day.nunique(),rate=y.mean(),
                    mean=p.mean(),brier=((p-y)**2).mean(),log_loss=log_loss(y,p,labels=[0,1]),
                    auc=roc_auc_score(y,p) if y.nunique()==2 else np.nan))
                if scope in ['entry','all'] and k!='constant':
                    for q,h in g.groupby(pd.qcut(p,5,duplicates='drop',labels=False),observed=True):
                        reliability.append(dict(scope=scope,market=m,model=k,bin=q,n=len(h),
                                                probability=h[k].mean(),observed=h.dollar_event.mean()))
    return pd.DataFrame(rows),pd.DataFrame(reliability)


def paired(idx,f,book,block):
    names=sorted(set(k for pair in PAIRS for k in pair))
    pnl=book.pivot(index='date',columns='strategy',values='net_pnl')[names].values.T/CAP
    n=len(idx)
    assert pnl.shape==(len(names),n)
    left=[names.index(k) for k,_ in PAIRS]
    right=[names.index(k) for _,k in PAIRS]
    losses=[]
    for cond in [f.usable,f.entry]:
        g=f[cond&f.dollar_event.notna()]
        delta=(g.ml-g.dollar_event)**2-(g.vol-g.dollar_event)**2
        losses.append(np.stack([np.bincount(g.day-idx[0],weights=delta,minlength=n),
                               np.bincount(g.day-idx[0],minlength=n)]))
    loss=np.stack(losses)
    def compute(ids):
        r=pnl[:,ids]
        stats=[sb.empirical_es95_pct(r),np.sqrt(252)*r.mean(-1)/r.std(axis=-1,ddof=1),100*r.sum(-1)]
        sums=loss[:,:,ids].sum(-1)
        return np.concatenate([v[left]-v[right] for v in stats]+[sums[:,0]/sums[:,1]],axis=0)
    point=compute(np.arange(n))
    rng=np.random.default_rng(SEED)
    draws=[]
    for _ in range(100):
        start=rng.integers(n,size=(100,(n+block-1)//block,1))
        ids=(start+np.arange(block)).reshape(100,-1)[:,:n]%n
        draws.append(compute(ids))
    lo,hi=np.quantile(np.hstack(draws),[.025,.975],axis=1)
    labels=[(a+'-'+b,k) for k in ('ES95_pp','Sharpe','net_pp') for a,b in PAIRS]
    labels+=[('ml-vol','brier_all'),('ml-vol','brier_entry')]
    return pd.DataFrame(labels,columns=['pair','metric']).assign(block=block,delta=point,lo=lo,hi=hi)


def alerts(f,o,a):
    rows=[]
    flags=[]
    for key in ('P','V','F'):
        for m,g in f.groupby('market'):
            z=g['alert_'+key].to_numpy()
            starts=np.flatnonzero(z&~np.r_[False,z[:-1]])
            ends=np.flatnonzero(z&~np.r_[z[1:],False])
            lengths=ends-starts+1
            rows.append(dict(strategy=key,market=m,valid=g.usable.sum(),alerts=z.sum(),
                     rate=z.sum()/g.usable.sum(),runs=len(starts),max_run=lengths.max(initial=0),
                     mean_run=lengths.mean() if len(lengths) else 0))
            # Episodes defined at decision time; high-vol streaks of >=5 days.
            hi=(g.high&g.usable).to_numpy()
            run=np.where(hi,np.arange(len(g))-np.maximum.accumulate(np.where(~hi,np.arange(len(g)),-1)),0)
            for state,cond in [('early',(run>=1)&(run<5)),('persistent',run>=5),('other',~hi&g.usable.to_numpy())]:
                v=g[cond]
                flags.append(dict(strategy=key,market=m,state=state,n=len(v),
                      alerts=z[cond].sum(),alert_rate=v['alert_'+key].mean(),event_rate=v.dollar_event.mean(),
                      mean_cut=v[{'P':'ml252','F':'ml_fixed','V':'vol252'}[key]].mean(),
                      missed=int(((v.dollar_event==1)&~v['alert_'+key]).sum())))
    counts=[]
    for name,g in a[~a.liquidation].groupby('strategy'):
        # Same-state shadow order with the filter switched off is added in risk.py.
        feasible=g.shadow_increase
        counts.append(dict(strategy=name,opportunities=len(g),flags=g.alert.sum(),blocked=g.blocked.sum(),
            actual_feasible=feasible.sum(),blocked_feasible=(feasible&g.blocked).sum(),
            blocked_ratio=(feasible&g.blocked).sum()/max(1,feasible.sum()),
            rescued=g.rescued.sum(),released=g.released.sum(),filled=g.filled_rescue.sum(),
            multi=(g.extra>1).sum(),flips=g.flipped.sum(),fallback=g.fallback.ne('').sum(),
            nonpositive=(g.delta<=0).sum(),flat=g.flat.sum()))
    diff=[]
    for left,right in PAIRS:
        l=o[o.strategy==left].set_index(['day','market'])
        r=o[o.strategy==right].set_index(['day','market']).reindex(l.index)
        same=l.held.eq(r.held)&~l.liquidation
        diff.append(dict(pair=left+'-'+right,common=same.sum(),common_proposal=(same&l.proposed.ne(r.proposed)&~l.no_notional).sum(),
                         common_order=(same&l.order.ne(r.order)).sum(),common_fill=(same&l.next_fill.ne(r.next_fill)).sum(),
                         all_fill=l.next_fill.ne(r.next_fill).sum(),holding_diff=l.held.ne(r.held).sum()))
    return dict(alerts=pd.DataFrame(rows),persistence=pd.DataFrame(flags),
                blocks=pd.DataFrame(counts),divergence=pd.DataFrame(diff))


def attribution(d,idx,f,b):
    annual=[]
    stress=[]
    detailed=[]
    ret=d['mark'][idx,0]/d['mark'][idx-1,0]-1
    yr=d['calendar'][idx].year
    for k,g in b.groupby('strategy'):
        for year in [0,*np.unique(yr)]:
            mask=(yr==year) if year else np.ones(len(idx),bool)
            for m in MARKETS:
                annual.append(dict(strategy=k,market=m,year=year,net_pct=100*(g['gross_pnl_'+m]-g['cost_'+m])[mask].sum()/CAP,
                    cost_pct=100*g['cost_'+m][mask].sum()/CAP))
            for state,z in [('down',ret<=-.02),('up',ret>=.02),('rest',abs(ret)<.02),('total',np.ones(len(ret),bool))]:
                x=g[mask&z]
                stress.append(dict(strategy=k,year=year,state=state,n=len(x),net_pct=100*x.net_pnl.sum()/CAP,
                              risk_pct=100*x.prior_cov_risk.mean(),
                              es_pct=sb.empirical_es95_pct(x.net_pnl.to_numpy()/CAP) if len(x) else np.nan))
        for m in MARKETS:
            features=f[f.market==m].sort_values('day').iloc[:-2]
            states=np.where(features.high,'high','normal')
            states=np.char.add(np.char.add(states,'_'),np.where(features.against,'against','aligned'))
            states=np.where(features.vol_ratio.isna()|~features.usable,'unknown',states)
            net=g['gross_pnl_'+m].to_numpy()[2:]-g['cost_'+m].to_numpy()[1:-1]
            cost=g['cost_'+m].to_numpy()[1:-1]
            for state in np.unique(states):
                select=states==state
                detailed.append(dict(strategy=k,market=m,state=state,n=select.sum(),
                               net_pct=net[select].sum()*100/CAP,cost_pct=cost[select].sum()*100/CAP))
            fee=g['cost_'+m].iloc[-1]
            detailed.append(dict(strategy=k,market=m,state='liquidation',n=1,net_pct=-fee*100/CAP,cost_pct=fee*100/CAP))
    annual=pd.DataFrame(annual)
    detail=pd.DataFrame(detailed)
    stress=pd.DataFrame(stress)
    total=b.groupby('strategy').net_pnl.sum()*100/CAP
    for tab in [annual[annual.year==0],detail,stress[(stress.year!=0)&(stress.state!='total')]]:
        np.testing.assert_allclose(tab.groupby('strategy').net_pct.sum(),total,atol=1e-9)
    return dict(attribution=annual,regimes=detail,stress=stress)


def sensitivity(d,eng,idx,b):
    frames=[]
    for rate in [2.5,5,10]:
        alt=b.copy()
        alt.trading_cost*=rate/5
        alt.net_pnl=alt.gross_pnl-alt.trading_cost
        eq=CAP+alt.groupby('strategy').net_pnl.cumsum()
        alt.drawdown=1-eq/eq.groupby(alt.strategy).cummax().clip(lower=CAP)
        frames.append(sb.summary(alt).reset_index().assign(case='cost_bps',value=str(rate)))
    for w in (63,126):
        sub=eng.run(idx,['P'+str(w),'V'+str(w)])
        sub.strategy=sub.strategy.str[0]
        frames.append(sb.summary(sub).reset_index().assign(case='window',value=str(w)))
    for i,m in enumerate(MARKETS):
        sub=eng.run(idx,['P','V','Q','R'],exclude=i)
        assert sub['position_'+m].eq(0).all()
        frames.append(sb.summary(sub).reset_index().assign(case='exclude',value=m))
    return pd.concat(frames,ignore_index=True)


def evaluate(d,eng,idx,f,tables):
    b=tables['ledger']
    o=tables['orders']
    a=tables['scenario_audit']
    scores,bins=prediction(f)
    result=dict(scores=scores,calibration=bins,intervals=pd.concat([paired(idx,f,b,k) for k in [20,40]]),
                sensitivity=sensitivity(d,eng,idx,b))
    result.update(attribution(d,idx,f,b))
    result.update(alerts(f,o,a))
    return result


def plots(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import matplotlib.dates as mdates
    book=pd.read_csv(out/'ledger.csv',parse_dates=['date'])
    summary=pd.read_csv(out/'summary.csv')
    colors={'P':'#006d72','V':'#ce4c20','Q':'#728195','F':'#6b4598','R':'#4b82b5','S':'#948049','M':'#b84c7f','E':'#aaa9aa'}
    periods=[('history','2020–23  /  Historical replay'),('main','2024–Nov 2026  /  Main sample')]
    fig,axes=plt.subplots(2,2,figsize=(13,7.4),layout='constrained',height_ratios=[1.6,1])
    for j,(period,title) in enumerate(periods):
        for k in ['Q','V','P']:
            a=book[(book.period==period)&(book.strategy==k)]
            for i,x in enumerate([a.net_pnl.cumsum()*100/CAP,-a.drawdown*100]):
                ax=axes[i,j]
                ax.plot(a.date,x,label={'P':'P   ML + marginal ES','V':'V   Volatility + marginal ES','Q':'Q   Q95'}[k],
                        color=colors[k],lw=1.7 if k=='P' else 1.25)
                ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
                ax.set_xlim(a.date.min()-pd.Timedelta(days=6),a.date.max()+pd.Timedelta(days=1))
                ax.xaxis.set_major_locator(mdates.YearLocator())
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
                ax.spines[['top','right']].set_visible(False)
        axes[0,j].set_title(title,loc='left',fontweight='bold')
        axes[0,j].legend(frameon=False,fontsize=9)
    for ax in axes.flat:
        ax.axhline(0,color='#9daab4',lw=.65)
        ax.grid(axis='y',alpha=.2)
    axes[0,0].set_ylabel('Cumulative net P&L / initial capital')
    axes[1,0].set_ylabel('Drawdown from peak')
    fig.savefig(out/'performance.png',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5.2),layout='constrained')
    for ax,(period,title) in zip(axes,periods):
        t=summary[(summary.period==period)&(summary.risk_pct>0)].copy()
        for _,group in t.groupby(['risk_pct','es95_pct']):
            r=group.iloc[0]
            text='/'.join(sorted(group.strategy))
            ax.scatter(r.risk_pct,r.es95_pct,s=75,color=colors[r.strategy],zorder=4)
            offsets={'M':(-17,-8),'S':(-10,10),'V':(-13,8)} if period=='history' else {}
            ax.annotate(text,(r.risk_pct,r.es95_pct),xytext=offsets.get(text,(6,5)),textcoords='offset points',weight='bold')
        v=t.loc[t.strategy=='V','risk_pct'].iloc[0]
        ax.axvspan(v-.25,v+.25,color='#bddce2',alpha=.3,label='V risk ±0.25 pp')
        ax.margins(.16,.2)
        ax.grid(alpha=.18)
        ax.spines[['top','right']].set_visible(False)
        ax.set_title(title,loc='left',weight='bold')
        ax.set_xlabel('Mean annualized position risk (%)')
        ax.legend(frameon=False,loc='upper left')
    axes[0].set_ylabel('Daily net ES95 (% of initial capital)')
    fig.suptitle('Risk and tail loss   |   Overlapping strategies share a label. Flat portfolios omitted.',fontsize=12)
    fig.savefig(out/'risk.png',dpi=160)
    plt.close(fig)
