"""Fixed historical replays; run from the project root."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
sys.path.insert(0,str(ROOT.parent/'v1.9.0'))
from audit import sb,bt
import research as old

BASE='move range vr5 mom21 mom63 mom252 avg_range NQ GC CL side'.split()
STATE='q_budget limit aligned room'.split()
EXTRA='used_risk gross concentration contribution drawdown pnl5'.split()
REG='vol_ratio against adverse_share shock'.split()
NAMES=BASE+STATE+EXTRA+REG
S=STATE+EXTRA
SMALL=BASE[7:]+S
GROUPS={'base':(BASE,1),'state':(BASE+STATE,1),'state2':(BASE+STATE,2),
        'expand':(BASE+S,1),'expand2':(BASE+S,2),'lean':(SMALL,2),
        'only':(S,2),'regml':(SMALL+REG,2)}
TABLES={}


def save(tag,name,frame):
    TABLES.setdefault(name,[]).append(frame.assign(period=tag))


def build_budget(d,first,last,tag):
    fold=sb.prior.downside_fold(d,bt.MARKETS,first,test_end=last)
    ref=np.array([a['reference_usd'] for a in fold['audit'] if 'reference_usd' in a])
    save(tag,'q95_audit',pd.DataFrame(fold['audit']))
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
    save(tag,'budget',pd.DataFrame(dict(market=bt.MARKETS,budget=k*ref,scale=k,ewma_pct=ref_risk,q95_pct=r)))
    return candidate(k),fold['test'],q/(k*ref)


def prepare(d,tag,first,test_year,last):
    target,dates,ratio=build_budget(d,first,last,tag)
    yr=d['calendar'][dates].year
    periods={'train':dates[yr<test_year-1],'match':dates[yr==test_year-1],'test':dates[yr>=test_year]}
    z=old.features(d,target,ratio)
    slow=pd.DataFrame(d['dollar_changes']).rolling(120,min_periods=100).std().clip(lower=25).to_numpy()
    vol=d['v20']/slow
    frames=[]
    for part,idx in periods.items():
        assert np.all(np.diff(idx)==1)
        book=sb.simulate(d,idx,{'pure':lambda t,h:target[t]})
        pos=book[sb.POSITION].to_numpy()
        cov=d['cov'][idx]
        marginal=np.einsum('tij,tj->ti',cov,pos)
        risk=np.sqrt(np.maximum(0,(pos*marginal).sum(1))*252)/bt.CAPITAL
        exposure=abs(pos*d['mark'][idx]*bt.MULT)
        gross=exposure.sum(1)
        pnl5=book.net_pnl.rolling(5,min_periods=1).sum().to_numpy()/bt.CAPITAL
        t=np.repeat(idx,3)
        i=np.tile(np.arange(3),len(idx))
        j=np.arange(len(t))//3
        s=np.sign(d['trend252'][t,i])
        h=np.maximum(0,s*pos[j,i])
        mat=old.matrix(z,t,i,h)
        extra=np.column_stack([risk[j],gross[j]/bt.CAPITAL,exposure[j,i]/np.maximum(gross[j],1),
               pos[j,i]*marginal[j,i]*252/bt.CAPITAL**2,book.drawdown.to_numpy()[j],pnl5[j]])
        X=np.column_stack([mat[:,:11],mat[:,15:],extra,vol[t,i],z[t,i,11]<0,z[t,i,13:15]])
        f=pd.DataFrame(X,columns=NAMES)
        f['day']=t
        f['date']=d['calendar'][t].strftime('%Y-%m-%d')
        f['i']=i
        f['market']=np.array(bt.MARKETS)[i]
        f['part']=part
        f['usable']=np.isfinite(X).all(1)&(s!=0)&d['feature_ok'][t,i]
        f['loss']=np.nan
        f['increment']=np.nan
        m=np.flatnonzero(f.usable.to_numpy() & (t<=idx[-1]-2) & d['label_ok'][t,i])
        u,v=t[m],i[m]
        move=s[m]*bt.MULT[v]*(d['close'][u+2,v]-d['close'][u+1,v])
        f.loc[m,'loss']=-move/d['v20'][u,v]
        ok=s[m]*pos[j[m]+1,v]>h[m]
        m=m[ok]
        u,v=t[m],i[m]
        c1,c2=[bt.COST_RATE*np.maximum(abs(d['close'][u+l,v])*bt.MULT[v],d['floor'][u+l-1,v]) for l in (1,2)]
        f.loc[m,'increment']=move[ok]-c1+np.where(s[m]*pos[j[m]+2,v]>h[m],c2,-c2)
        assert f.loc[f.loss.notna(),'day'].max()+2<=idx[-1]
        frames.append(f)
    f=pd.concat(frames,ignore_index=True)
    train=f.part=='train'
    for col,quant,dest in [('loss',.9,'cut'),('vol_ratio',.8,'v80'),('vol_ratio',.5,'v50')]:
        thresholds=f[train & f.usable].groupby('market')[col].quantile(quant)
        f[dest]=f.market.map(thresholds)
    f['tail']=(f.loss>f.cut).astype(float).where(f.loss.notna())
    f['gain']=(f.increment>0).astype(float).where(f.increment.notna())
    f['high']=f.vol_ratio>f.v80
    f['loss_usd']=f.loss*d['v20'][f.day.to_numpy(),f.i.to_numpy()]
    fixed=f[train].groupby('market').loss_usd.quantile(.90)
    f['dollar_event']=(f.loss_usd>f.market.map(fixed)).astype(float).where(f.loss.notna())
    obs=f[(f.part=='test')&f.loss.notna()]
    save(tag,'regime_audit',obs.groupby('high').agg(n=('loss','size'),standard_rate=('tail','mean'),
         dollar_rate=('dollar_event','mean'),mean_abs_usd=('loss_usd',lambda s:s.abs().mean())).reset_index())
    return target,periods,f


def fit(f,tag):
    scores,coef=[],[]
    for label in ('gain','tail','dollar_event'):
        train=(f.part=='train')&f[label].notna()
        test=(f.part=='test')&f[label].notna()
        base=f.loc[train,label].mean()
        for name,(cols,w) in GROUPS.items():
            scaler=StandardScaler().fit(f.loc[train,cols])
            weights=np.array([w if c in S else 1 for c in cols])
            def design(mask):
                return scaler.transform(f.loc[mask,cols])*weights
            model=LogisticRegression(C=.1,max_iter=1000).fit(design(train),f.loc[train,label])
            for c,b in zip(cols,model.coef_[0]*weights):
                coef.append(dict(label=label,model=name,feature=c,beta_std=b))
            key=label+'_'+name
            f.loc[f.usable,key]=model.predict_proba(design(f.usable))[:,1]
            for regime,mask in [('all',test),('high',test&f.high),('other',test&~f.high),
                                ('against',test&(f.against>0)),('active',test&(f.limit>=1))]:
                if not mask.any(): continue
                y,p=f.loc[mask,label],f.loc[mask,key]
                scores.append(dict(label=label,model=name,regime=regime,features=len(cols),
                    train=train.sum(),n=len(y),events=y.sum(),rate=y.mean(),mean=p.mean(),
                    brier=((p-y)**2).mean(),constant=((base-y)**2).mean(),logloss=log_loss(y,p,labels=[0,1]),
                    auc=roc_auc_score(y,p) if y.nunique()==2 else np.nan))
    save(tag,'scores',pd.DataFrame(scores))
    save(tag,'coefficients',pd.DataFrame(coef))
    if tag=='main':
        prior=pd.read_csv(ROOT.parent/'v1.9.0/results/opportunities.csv')
        new=f[f.gain.notna()].sort_values(['date','i'])
        assert list(new.date)==list(prior.date)
        np.testing.assert_allclose(new.increment,prior.increment,atol=1e-7)
        np.testing.assert_allclose(new.gain_state,prior.increment_state,atol=1e-6)


def simulate(d,target,periods,f,tag):
    shape=d['close'].shape
    def grid(values):
        a=np.zeros(shape,dtype=values.dtype)
        a[f.day,f.i]=values
        return a
    side=np.sign(target)
    K=np.floor(abs(target))
    valid=grid(f.usable)
    high=grid(f.high)&valid
    alerts={}
    for key in [*GROUPS,'usd_base','usd_expand','usd_regml']:
        col='dollar_event_'+key[4:] if key.startswith('usd_') else 'tail_'+key
        p=f[col]
        thresholds=f[f.part=='match'].groupby('market')[col].quantile(.8)
        f['trigger_'+key]=p>=f.market.map(thresholds)
        alerts[key]=grid(f['trigger_'+key])
    lows=f[f.part=='match'].groupby('market').tail_regml.quantile(.6)
    cool=grid((f.vol_ratio<=f.v50)|(f.tail_regml<=f.market.map(lows)))
    joint=alerts['regml']&high
    persistent=np.zeros_like(joint)
    for idx in periods.values():
        state=np.zeros(3,dtype=bool)
        for t in idx:
            state=(joint[t]|(state & ~cool[t]))&valid[t]
            persistent[t]=state
    def block(trigger):
        return lambda t,h:sb.gated_position(side[t],K[t],h,~trigger[t])
    rules={'pure':lambda t,h:target[t],
           'momentum':block(~(d['features'][:,:,4]*side>0)),
           'high':block(high),'joint':block(joint),'union':block(high|alerts['regml']),
           'half':lambda t,h:target[t]*np.where(persistent[t],.5,1.)}
    for k,v in alerts.items():
        rules[k]=block(v)
    match=periods['match']
    rules['usd_joint']=block(alerts['usd_regml']&high)
    profiles=sb.summary(sb.simulate(d,match,{k:rules[k] for k in ['joint','expand','usd_expand']}))
    scales={k:lambda t,h,k=k:k*target[t] for k in np.arange(20,41)/40}
    fixed_stats=sb.summary(sb.simulate(d,match,scales))
    for key,control in [('joint','fixed'),('expand','expand_fixed'),('usd_expand','usd_fixed')]:
        ref=profiles.loc[key,'risk_pct']
        mult=min(scales,key=lambda k:(round(abs(fixed_stats.loc[k,'risk_pct']-ref),12),-k))
        rules[control]=scales[mult]
        save(tag,'match',pd.DataFrame([dict(rule=key,mult=mult,risk=ref,fixed_risk=fixed_stats.loc[mult,'risk_pct'])]))
    book=sb.simulate(d,periods['test'],rules,final=True)
    assert book.groupby('strategy').size().eq(len(periods['test'])).all()
    assert (book.groupby('strategy').tail(1)[sb.POSITION]==0).all().all()
    np.testing.assert_allclose(book.gross_pnl-book.trading_cost,book.net_pnl,atol=1e-8)
    if tag=='main':
        prev=pd.read_csv(ROOT.parent/'v1.9.0/results/ledger.csv')
        for k in ['pure','momentum']:
            np.testing.assert_allclose(book[book.strategy==k].net_pnl,prev[prev.strategy==k].net_pnl,atol=1e-8)
    f['joint']=grid(f.trigger_regml)[f.day,f.i]&f.high
    save(tag,'signals',f[f.part!='train'])
    save(tag,'ledger',book)
    save(tag,'summary',sb.summary(book).reset_index())
    return book


def compare(d,idx,book,f,tag):
    prices=d['mark'][:,0]
    nq=prices[idx]/prices[idx-1]-1
    rows=[]
    for name,g in book.groupby('strategy'):
        r=g.net_pnl.to_numpy()/bt.CAPITAL
        for year in [0,*np.unique(d['calendar'][idx].year)]:
            mask=d['calendar'][idx].year==year if year else np.ones(len(idx),bool)
            for cut in (.015,.02,.03):
                bad=mask & (nq<=-cut)
                rows.append(dict(strategy=name,year=year,cut=cut,n=mask.sum(),down=bad.sum(),
                    net=100*r[mask].sum(),crash=100*r[bad].sum(),normal=100*r[mask & ~bad].sum(),
                    es95=sb.empirical_es95_pct(r[mask]),risk=100*g.prior_cov_risk.to_numpy()[mask].mean()))
    save(tag,'stress',pd.DataFrame(rows))
    n=len(idx)
    x=f[(f.part=='test')&f['tail'].notna()]
    diff=(x.tail_expand2-x['tail'])**2-(x.tail_state-x['tail'])**2
    sums=np.bincount(x.day-idx[0],weights=diff,minlength=n)
    count=np.bincount(x.day-idx[0],minlength=n)
    names=['joint','pure','fixed','high','regml','expand','expand_fixed','state','expand2','usd_expand','usd_fixed']
    pairs=[(0,j) for j in range(1,5)]+[(5,j) for j in [1,6,7,8]]+[(9,5),(9,10)]
    r=book.pivot(index='date',columns='strategy',values='net_pnl')[names].to_numpy().T/bt.CAPITAL
    def calc(sample):
        z=r[:,sample]
        es=sb.empirical_es95_pct(z)
        sr=np.sqrt(252)*z.mean(-1)/z.std(-1,ddof=1)
        b=sums[sample].sum(-1)/count[sample].sum(-1)
        return np.stack([b]+[m[a]-m[c] for m in (es,sr) for a,c in pairs])
    rng=np.random.default_rng(bt.SEED)
    samples=[]
    for _ in range(100):
        ids=(rng.integers(n,size=(100,(n+19)//20,1))+np.arange(20)).reshape(100,-1)[:,:n]%n
        samples.append(calc(ids))
    lo,hi=np.quantile(np.hstack(samples),[.025,.975],axis=1)
    save(tag,'intervals',pd.DataFrame(dict(metric=['expand2-state Brier']+[names[a]+'-'+names[c]+' '+m for m in ['ES95_pp','Sharpe'] for a,c in pairs],
                                          delta=calc(np.arange(n)),lo=lo,hi=hi)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        d=bt.prepare_data()
        for tag,first,start,last in [('main',2019,2024,bt.TEST_END),('history',2017,2020,pd.Timestamp('2023-12-31'))]:
            target,periods,f=prepare(d,tag,first,start,last)
            fit(f,tag)
            book=simulate(d,target,periods,f,tag)
            compare(d,periods['test'],book,f,tag)
        OUT.mkdir(exist_ok=True)
        for k,v in TABLES.items():
            pd.concat(v,ignore_index=True).to_csv(OUT/(k+'.csv'),index=False)
