"""v1.9.4: keep the v1.9.3 reference book and replace execution quotes separately."""
from pathlib import Path
import sys,hashlib
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import roc_auc_score
from prices import ROOT,DATA
import importlib.util
spec=importlib.util.spec_from_file_location('v193',ROOT.parent/'v1.9.3/study.py')
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
from inputs import replay,thresholds,bt,sb,PERIODS,MARKETS,StandardScaler,LogisticRegression
from risk import Engine,Scenarios

OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
GROUPS={'ES':['before_es','change_es'],'SD':['change_sd','turnover'],'Market':['vol_ratio','adverse_share']}
CORE=['Q','V','State','Tstate','Tplus','Amount4','Amount10']
def panel(g,eng):
    scores=prev.estimate(g,eng)
    use=g.usable&g.entry&g[prev.X].notna().all(axis=1)
    train=use&g.part.eq('train')&g['tail'].notna()
    test=use&g.part.eq('test')&g['tail'].notna()
    y=g.excess_delta.clip(lower=0)
    assert g.loc[train,'day'].max()+2<=g[g.part=='train'].day.max()
    cols={'Tstate':prev.S,'Tplus':prev.X}
    for k,v in GROUPS.items():
        cols['add_'+k]=prev.S+v
        cols['drop_'+k]=[c for c in prev.X if c not in v]
        for c in v: cols['only_'+c]=prev.S+[c]
    cols.update(Amount4=prev.S,Amount10=prev.X)
    rows=[]
    for name,features in cols.items():
        z=StandardScaler().fit(g.loc[train,features])
        amount=name.startswith('Amount')
        model=PoissonRegressor(alpha=.1,max_iter=1000) if amount else LogisticRegression(C=.1,max_iter=1500)
        scale=y[train].mean()
        model.fit(z.transform(g.loc[train,features]),y[train]/scale if amount else g.loc[train,'tail'])
        p=pd.Series(np.nan,index=g.index)
        x=z.transform(g.loc[use,features])
        p.loc[use]=model.predict(x)*scale if amount else model.predict_proba(x)[:,1]
        flags=np.zeros_like(eng.target,dtype=bool)
        for m,h in g.groupby('market'):
            s=p.loc[h.index]
            prior=s.where(h.part!='train').shift(1).rolling(252,min_periods=15).quantile(.8)
            cut=prior.fillna(s[h.part=='match'].quantile(.8)).where(h.part=='test')
            assert cut[h.part=='test'].notna().all()
            flags[h.day,h.i]=s>=cut
        if name in eng.flags: np.testing.assert_array_equal(flags,eng.flags[name])
        eng.flags[name]=flags
        g['prediction_'+name]=p
        g['alert_'+name]=flags[g.day,g.i]
        mask=test&g['alert_'+name]
        rows.append(dict(strategy=name,n=test.sum(),events=g['tail'][test].sum(),alerts=mask.sum(),
            hits=g['tail'][mask].sum(),dollar_share=y[mask].sum()/y[test].sum(),
            auc=roc_auc_score(g['tail'][test],p[test]),
            brier=np.nan if amount else ((p[test]-g['tail'][test])**2).mean(),
            mae=(p[test]-y[test]).abs().mean() if amount else np.nan,
            rmse=np.sqrt(((p[test]-y[test])**2).mean()) if amount else np.nan,
            constant_mae=(scale-y[test]).abs().mean(),constant_rmse=np.sqrt(((scale-y[test])**2).mean())))
    return pd.DataFrame(rows),list(dict.fromkeys([*CORE,'Tvol',*cols]))


def micro(d,idx):
    for row in pd.read_csv(DATA/'sources.csv').itertuples():
        assert hashlib.sha256((DATA/(row.symbol+'.json')).read_bytes()).hexdigest()==row.sha256
    f=pd.read_csv(DATA/'daily.csv')
    dd={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in d.items()}
    stats=[]
    for i,s in enumerate(['MNQ','MGC']):
        r=f[f.symbol==s].set_index('date').reindex(d['calendar'].strftime('%Y-%m-%d'))
        close=r.close.values
        valid=np.isfinite(close)
        assert valid[idx].all() and (close[idx]>0).all()
        volume=r.volume.fillna(0).values
        stats.append(dict(market=s,n=len(idx),zero=(volume[idx]<=0).sum(),
            different=(abs(close[idx]-d['mark'][idx,i])>.001).sum(),
            max_abs_diff=max(abs(close[idx]-d['mark'][idx,i]))))
        dd['mark'][valid,i]=dd['close'][valid,i]=close[valid]
        dd['eligible'][valid,i]=volume[valid]>0
        dx=np.diff(close,prepend=np.nan)*bt.MULT[i]
        dd['dollar_changes'][:,i]=dx
    for t in idx:
        a=dd['dollar_changes'][t-59:t+1]
        a=a[np.isfinite(a).all(axis=1)]
        assert len(a)>=45
        dd['cov'][t]=np.cov(a,rowvar=False)
    return dd,pd.DataFrame(stats)


def budget(d,target,idx,goal):
    # Budget exposure before integer truncation. No exposure expansion.
    risk=np.sqrt(np.maximum(np.einsum('ij,ijk,ik->i',target[idx],d['cov'][idx],target[idx])*252,0))/bt.CAPITAL*100
    assert np.isfinite(risk).all()
    factor=np.minimum(1,goal/np.maximum(risk,1e-9))
    t=target.copy()
    t[idx]*=factor[:,None]
    return t,pd.DataFrame(dict(day=idx,raw_risk=risk,multiplier=factor,goal=goal))


def study(period,d):
    a,parts,f,_,_=replay(d,period)
    f=thresholds(f)
    idx=parts['test']
    selection=pd.read_csv(ROOT.parent/'v1.9.3/results/match.csv')
    row=selection[(selection.period==period)&(selection.unit==.1)&selection.selected].iloc[0]
    target=a*10*row.scale
    saved=bt.MULT
    try:
        bt.MULT=saved/10
        dd=dict(d,dollar_changes=d['dollar_changes']/10,cov=d['cov']/100,floor=d['floor']/10)
        sc=Scenarios(dd)
        g=prev.build(dd,parts,f,target,sc)
        dummy=pd.DataFrame(dict(enabled=[False]*3,p80=[0.]*3))
        eng=Engine(dd,target,g,sc,dummy)
        preds,names=panel(g,eng)
        real,qa=micro(dd,idx)
        print(period,'fitted',flush=True)
        oldbook=pd.read_csv(ROOT.parent/'v1.9.3/results/ledger.csv')
        ledgers=[]; stats=[]; budgets=[]
        for case,data in [('proxy3',dd),('micro2',real),('mixed3',real),('proxy2',dd)]:
            t=target.copy()
            if case.endswith('2'): t[:,2]=0
            dynamic,dec=budget(data,t,idx,row.goal)
            budgets.append(dec.assign(case=case))
            risk=Scenarios(data)
            for sizing,x in [('fixed',t),('dynamic',dynamic)]:
                e=Engine(data,x,g,risk,dummy)
                e.flags=eng.flags
                keys=names if sizing=='fixed' and case in ['proxy3','micro2'] else CORE
                b,orders,_=e.run(idx,keys,detail=True)
                if case.endswith('2'): assert b.position_CL.eq(0).all()
                if case=='proxy3' and sizing=='fixed':
                    for name in ['Q','V','State','Tvol','Tstate','Tplus']:
                        original=oldbook[(oldbook.period==period)&(oldbook.unit==.1)&(oldbook.strategy==name)]
                        np.testing.assert_allclose(b.loc[b.strategy==name,'net_pnl'],original.net_pnl,atol=1e-7,rtol=0)
                ledgers.append(b.assign(case=case,sizing=sizing))
                for year,h in [('all',b),*b.groupby(b.date.str[:4])]:
                    r=sb.summary(h).reset_index()
                    r['flat']=r.strategy.map(h[sb.POSITION].eq(0).all(axis=1).groupby(h.strategy).sum())
                    r['risk_mae']=100*r.strategy.map((h.prior_cov_risk-row.goal/100).abs().groupby(h.strategy).mean())
                    stats.append(r.assign(case=case,sizing=sizing,year=year))
                print(period,case,sizing,flush=True)
        cols=['date','market','entry','tail','excess_delta']+[c for c in g if c.startswith(('prediction_','alert_'))]
        return dict(scores=preds,quotes=qa,signals=g.loc[g.part=='test',cols],
                    ledger=pd.concat(ledgers),summary=pd.concat(stats),budget=pd.concat(budgets))
    finally: bt.MULT=saved


if __name__=='__main__':
    with threadpool_limits(limits=1):
        data=bt.prepare_data()
        for tag in sys.argv[1:] or PERIODS:
            assert tag in PERIODS
            for name,tab in study(tag,data).items():
                tab.to_csv(OUT/f'{tag}_{name}.csv',index=False)
