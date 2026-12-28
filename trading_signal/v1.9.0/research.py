"""Fixed-split feature and incremental action-value study."""
from audit import bt,sb,OUT,original,stress
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits


def risk(d):
    dates=d['calendar']
    fold=sb.prior.downside_fold(d,bt.MARKETS,2019,test_end=bt.TEST_END)
    ref=np.array([a['reference_usd'] for a in fold['audit'] if 'reference_usd' in a])
    base=np.zeros_like(d['close'])
    for t in np.r_[fold['match'],fold['test']]:
        base[t]=bt.base_position(d,t)[2]
    ewma=base*fold['ewma']
    q=fold['calibrated_tree']*d['v20']
    def candidate(k):
        return np.where(fold['common'],np.sign(base)*np.minimum(abs(base),k*ref/np.maximum(q,1)),ewma)
    ref_risk=sb.summary(sb.simulate(d,fold['match'],{'ref':lambda t,h:ewma[t]})).loc['ref','risk_pct']
    grid={k:lambda t,h,a=candidate(k):a[t] for k in np.arange(.5,12.1,.5)}
    k,r=sb.match_scale(d,fold['match'],grid,ref_risk)
    pd.DataFrame(dict(market=bt.MARKETS,budget=k*ref,scale=k,ewma_pct=ref_risk,q95_pct=r)).to_csv(OUT/'budget.csv',index=False)
    target=candidate(k)
    assert np.isfinite(target[fold['test']]).all()
    return target,fold['test'],q/(k*ref)


def features(d,target,ratio):
    side=np.sign(d['trend252'])
    dx=d['dollar_changes']
    def roll(a,n):
        return pd.DataFrame(a).rolling(n,min_periods=n-2).sum().to_numpy()
    efficiency=side*roll(dx,63)/np.maximum(roll(abs(dx),63),1)
    align=side*np.sign(d['features'][:,:,3])
    trend=np.dstack([align,efficiency])
    down=roll(np.minimum(dx,0)**2,20)
    total=roll(dx**2,20)
    adverse=np.where(side>0,down,total-down)/np.maximum(total,1)
    shock=-side*roll(dx,5)/np.maximum(d['v20']*np.sqrt(5),1)
    x=np.dstack([d['features'],side,trend,adverse,shock,ratio,abs(target)])
    return x


def sample(d,dates,target,x):
    # Reset the reference ledger at training, matching and test boundaries.
    frames=[]
    for start,end,part in [(2019,2022,'train'),(2023,2023,'match'),(2024,2026,'test')]:
        yr=d['calendar'][dates].year
        idx=dates[(yr>=start)&(yr<=end)]
        book=sb.simulate(d,idx,{'Pure':lambda t,h:target[t]})
        pos=book[sb.POSITION].to_numpy()
        for j,t in enumerate(idx[:-2]):
            side=np.sign(target[t])
            H=np.maximum(0,side*pos[j])
            ok=np.isfinite(x[t]).all(1) & d['eligible'][t:t+3].all(0)
            for i in np.flatnonzero(ok & (side*pos[j+1]>H)):
                # Both policies converge to the same pure target at t+2.
                # Both first close any opposite position; only Enter adds a unit.
                s=side[i]
                held=pos[j,i]
                wait=s*H[i]
                enter=wait+s
                final=pos[j+2,i]
                c1,c2=bt.COST_RATE*np.maximum(abs(d['close'][t+1:t+3,i])*bt.MULT[i],d['floor'][t:t+2,i])
                move=s*bt.MULT[i]*(d['close'][t+2,i]-d['close'][t+1,i])
                delta=move-c1*(abs(enter-held)-abs(wait-held))-c2*(abs(final-enter)-abs(final-wait))
                assert np.isclose(delta,move-c1+(c2 if final*s>=H[i]+1 else -c2))
                frames.append(dict(part=part,date=d['calendar'][t].strftime('%Y-%m-%d'),day=t,i=i,
                    market=bt.MARKETS[i],side=s,held=held,H=H[i],weak=x[t,i,11]<0,
                    daily=move-c1-c2,increment=delta))
    return pd.DataFrame(frames)


def matrix(x,t,i,h):
    z=x[t,i]
    return np.column_stack([z,h,np.maximum(0,np.floor(z[:,-1])-h)])


def fit(f,x):
    a=matrix(x,f.day.to_numpy(),f.i.to_numpy(),f.H.to_numpy())
    groups={'base':list(range(11)),'trend':list(range(13)),
            'adverse':list(range(11))+[13,14],'state':list(range(11))+[15,16,17,18],
            'full':list(range(19))}
    models={}
    rows=[]
    for goal in ['daily','increment']:
        y=(f[goal]>0).to_numpy()
        tr=(f.part=='train').to_numpy()
        for name,cols in groups.items():
            m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
            m.fit(a[tr][:,cols],y[tr])
            p=m.predict_proba(a[:,cols])[:,1]
            f[goal+'_'+name]=p
            models[goal+'_'+name]=(m,cols)
            for group,g in [('all',f[f.part=='test']),('weak',f[(f.part=='test')&f.weak]),
                            ('aligned',f[(f.part=='test')&~f.weak]),('match',f[f.part=='match']),
                            *f[f.part=='test'].groupby(f.date.str[:4])]:
                k=g.index.to_numpy()
                yes=p[k]>=.5
                c=y[f.part=='match'].mean()
                rows.append(dict(goal=goal,model=name,group=group,n=len(k),win=y[k].mean(),
                    constant=c,baseline=((y[k]-c)**2).mean(),brier=((p[k]-y[k])**2).mean(),
                    auc=roc_auc_score(y[k],p[k]) if np.unique(y[k]).size==2 else np.nan,
                    passed=yes.sum(),pass_win=y[k][yes].mean() if yes.any() else np.nan,
                    pass_avg_bp=g.loc[yes,goal].mean()*1e4/bt.CAPITAL))
    pd.DataFrame(rows).to_csv(OUT/'scores.csv',index=False)
    f.to_csv(OUT/'opportunities.csv',index=False)
    return models


def simulate(d,x,target,models):
    ids=d['test_idx']
    match=np.flatnonzero(d['calendar'].year==2023)
    side=np.sign(target)
    # Cache probabilities for every possible aligned holding, not the future reference path.
    max_h=int(np.max(abs(target[np.r_[match,ids]])))+1
    valid=np.isfinite(x).all(2) & (side!=0)
    t,i=np.where(valid & (d['calendar'].year>=2023)[:,None])
    prob={}
    for name,(m,cols) in models.items():
        p=np.full((len(x),3,max_h+1),np.nan)
        for h in range(max_h+1):
            p[t,i,h]=m.predict_proba(matrix(x,t,i,np.full(len(t),h))[:,cols])[:,1]
        prob[name]=p
    def policy(name,mode):
        def choose(t,held):
            h=np.maximum(0,side[t]*held).astype(int)
            p=prob[name][t,np.arange(3),h]
            k=abs(target[t])
            if mode in ['scale','momscale','entry_scale','entry_mom']:
                k=k*np.where(np.isfinite(p),np.clip(.75+2.5*(p-.5),.5,1),1)
                if mode in ['entry_scale','entry_mom']:
                    k=np.maximum(k,np.minimum(h,abs(target[t])))
            ok=np.isfinite(p) if mode!='gate' else p>=.5
            if mode in ['entry_mom','momscale']:
                ok &= side[t]*d['features'][t,:,4]>0
            return sb.gated_position(side[t],np.floor(k),held,ok)
        return choose
    rules={'pure':lambda t,h:target[t],'momentum':lambda t,h:sb.gated_position(
        side[t],np.floor(abs(target[t])),h,side[t]*d['features'][t,:,4]>0)}
    for name in models:
        rules[name]=policy(name,'gate')
    rules['scale']=policy('increment_full','scale')
    rules['mom_scale']=policy('increment_full','momscale')
    ref=sb.summary(sb.simulate(d,match,{'scale':rules['scale']})).loc['scale','risk_pct']
    cand={k:lambda t,h,k=k:target[t]*k for k in np.arange(21)/20}
    factor,rr=sb.match_scale(d,match,cand,ref,True)
    rules['fixed']=cand[factor]
    rules['entry_scale']=policy('increment_full','entry_scale')
    rules['entry_mom']=policy('increment_full','entry_mom')
    entry_ref=sb.summary(sb.simulate(d,match,{'entry_scale':rules['entry_scale']})).loc['entry_scale','risk_pct']
    def entry_fixed(t,h,k):
        raw=abs(target[t])
        return side[t]*np.maximum(np.floor(k*raw),np.minimum(np.maximum(0,side[t]*h),np.floor(raw)))
    entry_grid={k:lambda t,h,k=k:entry_fixed(t,h,k) for k in np.arange(21)/20}
    ef,er=sb.match_scale(d,match,entry_grid,entry_ref,True)
    rules['entry_fixed']=entry_grid[ef]
    pd.DataFrame([dict(mode='daily',factor=factor,scale_risk=ref,fixed_risk=rr),
                  dict(mode='entry',factor=ef,scale_risk=entry_ref,fixed_risk=er)]).to_csv(OUT/'match.csv',index=False)
    book=sb.simulate(d,ids,rules,final=True)
    book.to_csv(OUT/'ledger.csv',index=False)
    sb.summary(book).to_csv(OUT/'summary.csv')
    stress(d,book,'scale','fixed','new')
    annual=[]
    for (name,year),g in book.groupby(['strategy',book.date.str[:4]]):
        annual.append(dict(strategy=name,year=year,net_pct=100*g.net_pnl.sum()/bt.CAPITAL,
                           risk_pct=100*g.prior_cov_risk.mean(),es_pct=sb.empirical_es95_pct(g.net_pnl.to_numpy()/bt.CAPITAL)))
    pd.DataFrame(annual).to_csv(OUT/'annual.csv',index=False)
    return book


def intervals(d,f,book):
    ids=d['test_idx']
    n=len(ids)
    a=f[f.part=='test']
    loss=np.zeros((2,n))
    y=(a.increment>0).astype(float)
    np.add.at(loss[0],a.day.to_numpy()-ids[0],(a.increment_full-y)**2-(a.increment_base-y)**2)
    np.add.at(loss[1],a.day.to_numpy()-ids[0],1)
    r=book.pivot(index='date',columns='strategy',values='net_pnl')[['scale','fixed','entry_scale','entry_fixed','increment_base','daily_base']].to_numpy().T/bt.CAPITAL
    def compute(idx):
        v=r[:,idx]
        sr=np.sqrt(252)*v.mean(-1)/v.std(-1,ddof=1)
        es=sb.empirical_es95_pct(v)
        w=loss[:,idx].sum(-1)
        return np.stack([w[0]/w[1],sr[0]-sr[1],es[0]-es[1],sr[2]-sr[3],es[2]-es[3],sr[4]-sr[5],es[4]-es[5]])
    rng=np.random.default_rng(bt.SEED)
    draws=[]
    for _ in range(100):
        idx=(rng.integers(n,size=(100,(n+19)//20,1))+np.arange(20)).reshape(100,-1)[:,:n]%n
        draws.append(compute(idx))
    lo,hi=np.quantile(np.hstack(draws),[.025,.975],axis=1)
    pd.DataFrame(dict(metric=['brier','sharpe','es95_pp','entry_sharpe','entry_es95_pp','label_sharpe','label_es95_pp'],delta=compute(np.arange(n)),lo=lo,hi=hi)).to_csv(OUT/'intervals.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        d=bt.prepare_data()
        original(d)
        target,dates,ratio=risk(d)
        x=features(d,target,ratio)
        f=sample(d,dates,target,x)
        models=fit(f,x)
        book=simulate(d,x,target,models)
        intervals(d,f,book)
