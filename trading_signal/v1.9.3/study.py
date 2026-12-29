"""Position granularity, four-state ablation and incremental portfolio loss."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'v1.9.2'))
from inputs import bt,sb,MARKETS,PERIODS,SEED,old,replay,thresholds,StandardScaler,LogisticRegression
from risk import Engine,Scenarios
from postcap import impose

V=['vol20',*MARKETS]
S=V+old.STATE
X=S+['before_es','change_es','change_sd','turnover','vol_ratio','adverse_share']
MODELS={'V':V,'State':S,'Tvol':V,'Tstate':S,'Tplus':X}


def calibrate(d,a,match,goal):
    grid=np.arange(1,41)/40
    policies={k:lambda t,h,k=k:a[t]*k for k in grid}
    r=sb.summary(sb.simulate(d,match,policies)).risk_pct
    k=min(grid,key=lambda v:(abs(r[v]-goal),-v))
    return k,pd.DataFrame({'scale':grid,'risk':r.values,'goal':goal,'selected':grid==k})


def build(d,parts,f,a,sc):
    events=[]
    f=f.copy()
    f['limit']=abs(a[f.day,f.i])
    f['entry']=False
    for part,idx in parts.items():
        book=sb.simulate(d,idx,{'Q':lambda t,h:a[t]})
        pos=book[sb.POSITION].values
        mask=f.part==part
        aligned=np.maximum(pos.ravel()*f.loc[mask,'side'].values,0)
        f.loc[mask,'aligned']=aligned
        f.loc[mask,'room']=np.maximum(np.floor(f.loc[mask,'limit'])-aligned,0)
        if part=='train':
            cut=np.quantile(-book.net_pnl.values[1:],.9)
        for j,t in enumerate(idx[:-1]):
            if not np.isfinite(bt.order_notional(d,t)).all(): continue
            h=pos[j]
            yes=impose(d,t,h,a[t])
            s=np.sign(a[t]).astype(int)
            held=np.maximum(s*h,0)
            tradable=d['eligible'][t+1]
            actual=np.where(tradable,yes,h)
            np.testing.assert_array_equal(actual,pos[j+1])
            for i in np.flatnonzero((yes*s>held)&d['eligible'][t]):
                veto=a[t].copy()
                veto[i]=s[i]*held[i]
                no=impose(d,t,h,veto)
                def sd(z): return np.sqrt(max(z@d['cov'][t]@z,0))
                def loss(z):
                    p=np.where(tradable,z,h)
                    price=np.maximum(abs(d['close'][t+1])*bt.MULT,d['floor'][t])
                    fee=np.where(p==h,0,abs(p-h)*price*bt.COST_RATE).sum()
                    return fee-p@(bt.MULT*(d['mark'][t+2]-d['mark'][t+1]))
                y=np.nan
                if j+2<len(idx):
                    ly,ln=loss(yes),loss(no)
                    assert np.isclose(ly,book.trading_cost.iloc[j+1]-book.gross_pnl.iloc[j+2])
                    y=max(0,ly-cut)-max(0,ln-cut)
                events.append(dict(day=t,i=i,entry=True,cut=cut,excess_delta=y,
                            before_es=sc.risk(t,no),change_es=sc.risk(t,yes)-sc.risk(t,no),
                            change_sd=sd(yes)-sd(no),turnover=(abs(yes-h)-abs(no-h))@bt.order_notional(d,t)))
    f=f.drop(columns='entry').merge(pd.DataFrame(events),on=['day','i'],how='left',validate='1:1')
    f['entry']=f.entry.eq(True)
    f['tail']=(f.excess_delta>0).astype(float).where(f.excess_delta.notna())
    return f


def estimate(f,engine):
    rows=[]
    for name,cols in MODELS.items():
        tail=name.startswith('T')
        label='tail' if tail else 'dollar_event'
        usable=f.usable & (f.entry if tail else True)&f[cols].notna().all(axis=1)
        train=usable&f.part.eq('train')&f[label].notna()
        test=usable&f.part.eq('test')&f[label].notna()
        assert f.loc[train,'day'].max()+2<=f[f.part=='train'].day.max()
        scaler=StandardScaler().fit(f.loc[train,cols])
        model=LogisticRegression(C=.1,max_iter=1500).fit(scaler.transform(f.loc[train,cols]),f.loc[train,label])
        score='score_'+name
        f.loc[usable,score]=model.predict_proba(scaler.transform(f.loc[usable,cols]))[:,1]
        flags=np.zeros_like(engine.target,dtype=bool)
        for m,g in f.groupby('market'):
            z=g[score]
            past=z.where(g.part!='train').shift(1).rolling(252,min_periods=15 if tail else 126).quantile(.8)
            limit=past.fillna(z[g.part=='match'].quantile(.8)).where(g.part=='test')
            assert limit[g.part=='test'].notna().all()
            flags[g.day,g.i]=z>=limit
            f.loc[g.index,'threshold_'+name]=limit
        f['flag_'+name]=flags[f.day,f.i]
        if name=='V': np.testing.assert_array_equal(flags[f.day[test],f.i[test]],engine.flags['V'][f.day[test],f.i[test]])
        engine.flags[name]=flags
        y=f.loc[test,label]
        p=f.loc[test,score]
        rows.append(dict(strategy=name,train_n=train.sum(),train_events=f.loc[train,label].sum(),
            test_n=len(y),events=y.sum(),brier=((y-p)**2).mean(),auc=roc_auc_score(y,p) if y.nunique()>1 else np.nan,
            alerts=f.loc[test,'flag_'+name].sum(),hits=f.loc[test&f['flag_'+name],label].sum()))
    return pd.DataFrame(rows)


def compare(book):
    rows=[]
    for left,right in [('State','V'),('Tstate','Tvol'),('Tplus','Tstate'),('Tplus','Tvol'),('Tplus','V')]:
        r=book.pivot(index='date',columns='strategy',values='net_pnl')[[left,right]].values.T/bt.CAPITAL
        n=r.shape[1]
        rng=np.random.default_rng(SEED)
        samples=[]
        def calc(v):
            return np.stack([sb.empirical_es95_pct(v),np.sqrt(252)*v.mean(-1)/v.std(axis=-1,ddof=1)])
        for _ in range(100):
            sel=(rng.integers(n,size=(100,(n+19)//20,1))+np.arange(20)).reshape(100,-1)[:,:n]%n
            z=calc(r[:,sel])
            samples.append(z[:,0]-z[:,1])
        q=np.quantile(np.hstack(samples),[.025,.975],axis=1)
        base=calc(r)
        for j,key in enumerate(['ES95','Sharpe']):
            rows.append(dict(pair=left+'-'+right,metric=key,delta=base[j,0]-base[j,1],lo=q[0,j],hi=q[1,j]))
    return pd.DataFrame(rows)


def run():
    d=bt.prepare_data()
    mult=bt.MULT
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    tables={}
    for tag in PERIODS:
        a,parts,f,_,_=replay(d,tag)
        f=thresholds(f)
        match=parts['match']
        goal=sb.summary(sb.simulate(d,match,{'Q':lambda t,h:a[t]})).loc['Q','risk_pct']
        for u in [1,10]:
            try:
                bt.MULT=mult/u
                dd=dict(d,dollar_changes=d['dollar_changes']/u,cov=d['cov']/u**2,floor=d['floor']/u)
                k,grid=calibrate(dd,a*u,match,goal)
                print(tag,u,k,goal,flush=True)
                target=a*u*k
                sc=Scenarios(dd)
                g=build(dd,parts,f,target,sc)
                engine=Engine(dd,target,g,sc,pd.DataFrame(dict(enabled=[False]*3,p80=[0.]*3)))
                scores=estimate(g,engine)
                book,orders,audit=engine.run(parts['test'],['Q',*MODELS],detail=True)
                if u==1:
                    ref=pd.read_csv(ROOT.parent/'v1.9.2/results/ledger.csv')
                    for m in ['Q','V']:
                        np.testing.assert_allclose(book[book.strategy==m].net_pnl,ref[(ref.period==tag)&(ref.strategy==m)].net_pnl,atol=1e-7)
                sums=[]
                for year,sub in [('all',book),*book.groupby(book.date.str[:4])]:
                    stats=sb.summary(sub).reset_index()[['strategy','risk_pct','es95_pct','net_sharpe','net_pct','cost_pct']]
                    flat=sub[sb.POSITION].eq(0).all(axis=1)
                    stats['flat']=stats.strategy.map(flat.groupby(sub.strategy).sum())
                    for c in sb.POSITION:
                        stats[c+'_days']=stats.strategy.map(sub[c].ne(0).groupby(sub.strategy).sum())
                    sums.append(stats.assign(year=year))
                summary=pd.concat(sums)
                print(summary[summary.year=='all'].round(4).to_string(index=False),flush=True)
                for name,frame in dict(match=grid,summary=summary,scores=scores,ledger=book,
                     signals=g[g.part=='test'],intervals=compare(book),blocks=audit).items():
                    tables.setdefault(name,[]).append(frame.assign(period=tag,unit=1/u))
            finally:
                bt.MULT=mult
    for name,frames in tables.items():
        pd.concat(frames,ignore_index=True).to_csv(out/(name+'.csv'),index=False)


if __name__=='__main__':
    with threadpool_limits(limits=1): run()
