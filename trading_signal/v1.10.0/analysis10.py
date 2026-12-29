"""Paired inference for fixed policies and risk-gap attribution."""
from core import *
from targets import BATCH,audit
def draws(tag,ledger):
    names=[mode+'_'+name for mode in MODES for name in NAMES]
    ledger=ledger.copy()
    ledger['key']=ledger['mode']+'_'+ledger.strategy
    pnl=ledger.pivot(index='date',columns='key',values='net_pnl')[names].values.T/1e4
    risk=ledger.pivot(index='date',columns='key',values='prior_cov_risk')[names].values.T*100
    pairs=[(mode,p,mode+'_'+p.split('-')[0],mode+'_'+p.split('-')[1]) for mode in MODES for p in PAIRS]
    pairs += [('dynamic-fixed',name,'dynamic_'+name,'fixed_'+name) for name in NAMES]
    n=pnl.shape[1];rows=[]
    for length in [20,40]:
        rng=np.random.default_rng(20261202);chunks=[]
        for j in range(100):
            ix=(rng.integers(n,size=(100,(n+length-1)//length,1))+np.arange(length)).reshape(100,-1)[:,:n]%n
            a=pnl[:,ix]
            chunks.append(np.stack([tail(a),sharpe(a),a.sum(-1),risk[:,ix].mean(-1)]))
        values=np.concatenate(chunks,axis=-1)
        assert values.shape==(4,12,10000) and np.isfinite(values).all()
        for mode,p,x,y in pairs:
            v=values[:,names.index(x)]-values[:,names.index(y)]
            for metric,seq in zip(['es','sr','net','risk'],v):
                lo,hi=np.quantile(seq,[.025,.975])
                rows.append(dict(period=tag,mode=mode,pair=p,block=length,metric=metric,lo=lo,hi=hi,includes_zero=lo<=0<=hi))
        print(tag,length,flush=True)
    return rows
def report():
    diffs=[];gaps=[];intervals=[];regimes=[];annual=[];counts=[];byday=[]
    for tag in TAGS:
        data=read(tag+'_ledger')
        m=read(tag+'_metrics')
        states=pd.read_csv(V98/'results'/f'{tag}_state.csv')
        assert (states['asof']<states.date).all()
        intervals+=draws(tag,data)
        for mode in MODES:
            h=data[data['mode']==mode]
            for name in NAMES:
                b=h[h.strategy==name].reset_index(drop=True)
                assert b.date.tolist()==states.date.tolist()
                x=b[['position_NQ','position_GC']].values
                adds=np.maximum(0,abs(x[1:])-np.maximum(0,np.sign(x[1:])*x[:-1]))
                counts.append(dict(period=tag,mode=mode,strategy=name,fills=(adds>0).sum(),units=adds.sum(),any_trade=(np.diff(x,axis=0)!=0).sum()))
                for state in ['normal','high']:
                    a=b[states.state==state]
                    regimes.append(dict(period=tag,mode=mode,strategy=name,state=state,n=len(a),
                         risk=a.prior_cov_risk.mean()*100,**stats(a.net_pnl.values/1e4)))
                for year,z in b.groupby(b.date.str[:4]):
                    annual.append(dict(period=tag,mode=mode,strategy=name,year=year,n=len(z),risk=z.prior_cov_risk.mean()*100,
                      net=z.net_pnl.sum()/1e4,cost=z.trading_cost.sum()/1e4,
                      NQ=(z.gross_pnl_NQ-z.cost_NQ).sum()/1e4,GC=(z.gross_pnl_GC-z.cost_GC).sum()/1e4))
            r=h.pivot(index='date',columns='strategy',values='prior_cov_risk')*100
            for pair in PAIRS:
                a,b=pair.split('-')
                diff=r[a]-r[b]
                gaps.append(dict(period=tag,mode=mode,pair=pair,mean=diff.mean(),daily_abs=abs(diff).mean(),
                    daily_p95=abs(diff).quantile(.95),daily_max=abs(diff).max(),share_over=(abs(diff)>.25).mean()))
                if pair=='B1-V':
                    frame=pd.DataFrame(dict(period=tag,mode=mode,date=r.index,B1=r.B1,V=r.V,gap=diff))
                    byday.append(frame.reset_index(drop=True))
            for case in ['5bps','10bps','1pct']:
                z=m[(m['mode']==mode)&(m.case==case)].set_index('strategy')
                for pair in PAIRS:
                    a,b=pair.split('-')
                    d={k:z.loc[a,k]-z.loc[b,k] for k in ['net','cost','es','sr','mdd','risk','turnover_pct','flat']}
                    diffs.append(dict(period=tag,mode=mode,case=case,pair=pair,**d,balanced=abs(d['risk'])<=.25,
                        direction=d['es']<0 and d['sr']>=0))
        for case in ['5bps','10bps','1pct']:
            for name in NAMES:
                z=m[(m.strategy==name)&(m.case==case)].set_index('mode')
                d={k:z.loc['dynamic',k]-z.loc['fixed',k] for k in ['net','cost','es','sr','mdd','risk','turnover_pct','flat']}
                diffs.append(dict(period=tag,mode='dynamic-fixed',case=case,pair=name,**d,balanced=abs(d['risk'])<=.25,direction=d['es']<0 and d['sr']>=0))
    write('daily_gaps',pd.concat(byday));write('risk_gaps',gaps);write('effects',diffs)
    write('regimes',regimes);write('annual',annual);write('counts',counts);write('intervals',intervals)
    log(f'Paired day inference complete, {len(intervals)} intervals for 20/40 days. Wrote risk_gaps, regimes, effects, counts, annual.')
def collect(save=False):
    frames=[]
    for start,marker in enumerate(sorted(BATCH.glob('*.sha256'))):
        key=10*start+1
        assert int(marker.stem)==key
        f=marker.with_suffix('.csv')
        assert sha(f)==marker.read_text()
        df=pd.read_csv(f);audit(df,key);frames.append(df)
    a=pd.concat(frames,ignore_index=True)
    summary=[];freq=[]
    for tag,g in a.groupby('period'):
        for k in ['target','risk','daily_gap','es','sr','net','es10','sr10','B1_mae','V_mae']:
            lo,med,hi=g[k].quantile([.025,.5,.975])
            summary.append(dict(period=tag,n=len(g),metric=k,lo=lo,median=med,hi=hi))
        for metric,mask in [('balanced',g.balanced),('es_better',g.es<0),('sr_better',g.sr>=0),('point',g.point),('robust',g.robust)]:
            p=mask.mean()
            freq.append(dict(period=tag,n=len(g),metric=metric,count=mask.sum(),rate=p,mcse=np.sqrt(p*(1-p)/len(g))))
    print(pd.DataFrame(freq).round(5).to_string(index=False))
    if save:
        write('target_draws',a);write('target_quantiles',summary);write('target_frequency',freq)
        log(f'Checked {len(frames)} complete paired batches with hashes, {len(a)//2} target draws per period.')
if __name__=='__main__':
    if len(sys.argv)==1:report()
    else:collect('--save' in sys.argv)
