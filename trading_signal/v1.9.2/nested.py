"""Additional feature audit. All variants contain actual dollar volatility.
P itself does not include the raw level of 20-day dollar volatility.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from inputs import old,MARKETS,sb,StandardScaler,LogisticRegression,rolling_threshold,SEED

VARS=['vol20',*MARKETS]
GROUPS={'V0':VARS,'Vbudget':VARS+old.STATE[:2],'Vstate':VARS+old.STATE,
        'Vportfolio':VARS+old.S,'Vmarket':['vol20',*old.BASE],
        'Vall':['vol20',*old.BASE,*old.S]}


def audit_features(f,idx,engine,tables):
    # A common evaluation set, including union of all entry opportunities in Q.
    train=f.part.eq('train')&f.dollar_event.notna()
    use=f.usable
    scores=tables['signals'].copy()
    rows=[]
    coefs=[]
    risks=[]
    for name,features in GROUPS.items():
        assert len(features)==len(set(features))
        z=StandardScaler().fit(f.loc[train,features])
        lr=LogisticRegression(C=.1,max_iter=1000).fit(z.transform(f.loc[train,features]),f.loc[train,'dollar_event'])
        for col,value in zip(features,lr.coef_[0]):
            coefs.append(dict(strategy=name,feature=col,beta_std=value))
        pred=pd.Series(np.nan,index=f.index)
        pred.loc[use]=lr.predict_proba(z.transform(f.loc[use,features]))[:,1]
        if name=='V0': np.testing.assert_allclose(pred,f.vol,equal_nan=True)
        flags=engine.flags['V'].copy()
        for _,g in f.groupby('market'):
            p=pred.loc[g.index]
            limit,_=rolling_threshold(p,g.part,252)
            flags[g.day,g.i]=p>=limit
        engine.flags[name]=flags
        scores[name]=pred.loc[f.part=='test'].to_numpy()
        if name=='V0': np.testing.assert_array_equal(flags[idx],engine.flags['V'][idx])
    book=engine.run(idx,list(GROUPS))
    stats=sb.summary(book)
    ref=tables['ledger']
    np.testing.assert_array_equal(book[book.strategy=='V0'][sb.POSITION].values,ref[ref.strategy=='V'][sb.POSITION].values)
    for scope,mask in [('all',scores.usable),('entry',scores.entry),('high',scores.high)]:
        g=scores[mask&scores.dollar_event.notna()]
        y=g.dollar_event
        counts=np.bincount(g.day-idx[0],minlength=len(idx))
        delta=[]
        for name in GROUPS:
            p=g[name]
            assert p.notna().all()
            v=(p-y)**2
            delta.append(np.bincount(g.day-idx[0],weights=v-(g.vol-y)**2,minlength=len(idx)))
            rows.append(dict(scope=scope,strategy=name,n=len(g),auc=roc_auc_score(y,p),
                             brier=v.mean(),delta_brier=v.mean()-((g.vol-y)**2).mean()))
        rng=np.random.default_rng(SEED)
        distribution=[]
        for _ in range(100):
            starts=rng.integers(len(idx),size=(100,(len(idx)+19)//20,1))
            sel=(starts+np.arange(20)).reshape(100,-1)[:,:len(idx)]%len(idx)
            distribution.append(np.stack(delta)[:,sel].sum(-1)/counts[sel].sum(-1))
        q=np.quantile(np.hstack(distribution),[.025,.975],axis=1)
        for r,(lo,hi) in zip(rows[-len(GROUPS):],q.T):
            r.update(lo=lo,hi=hi)
    for name,row in stats.iterrows():
        diff=row-stats.loc['V0']
        risks.append(dict(strategy=name,**row,delta_es_pp=diff.es95_pct,delta_sr=diff.net_sharpe,
                          delta_risk_pp=diff.risk_pct,delta_net_pp=diff.net_pct))
    return dict(nested_scores=pd.DataFrame(rows),nested_strategies=pd.DataFrame(risks),
                nested_coefficients=pd.DataFrame(coefs),nested_ledger=book)
