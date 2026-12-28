"""Reproduce the frozen 1-day signal and test other forecast horizons."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'v1.8.8'))
import signal_backtest as sb
bt = sb.bt
OUT = ROOT/'results'
H = [1,5,10,20]


def fit(d,h):
    cal = d['calendar']
    side = np.sign(d['trend252'])
    x = np.dstack((d['features'],side))
    price = d['close']
    cost = bt.COST_RATE*np.maximum(abs(price[1:])*bt.MULT,d['floor'][:-1])
    pnl = np.full_like(side,np.nan)
    n = len(price)-1-h
    valid = d['feature_ok'] & (side != 0) & np.isfinite(side)
    both = d['eligible'][1:n+1] & d['eligible'][1+h:]
    pnl[:n] = np.where(both,side[:n]*bt.MULT*(price[1+h:]-price[1:n+1])
                       -cost[:n]-cost[h:],np.nan)
    end = np.arange(len(price))+1+h
    frames, logs = [],[]
    for y in (2024,2025,2026):
        windows = sb.prior.split_masks(d,bt.MARKETS,y)[3]
        masks = []
        record = dict(year=y,h=h)
        for name in ('train','validation','forecast_calibration','test'):
            w = windows[name]
            rows = (np.arange(len(price))>=w[0]) & (end<=w[-1])
            mask = valid & np.isfinite(pnl) & rows[:,None]
            masks.append(mask)
            record[name] = mask.sum()
            record[name+'_last'] = cal[end[np.where(mask)[0].max()]].date()
        tr,va,ca,te = masks
        a = x[tr][:,:7]
        mu,sd = a.mean(0),a.std(0)
        sd[sd==0] = 1
        def X(mask):
            return bt.transform(x[mask],mu,sd)
        models = dict(logistic=sb.LogisticRegression(C=1,max_iter=1000),
                      tree=sb.HistGradientBoostingClassifier(max_depth=2,max_iter=60,
                      learning_rate=.05,early_stopping=False,random_state=bt.SEED))
        for key,m in models.items():
            m.fit(X(tr),pnl[tr]>0)
            record[key] = log_loss(pnl[va]>0,m.predict_proba(X(va)))
        key = min(models,key=record.get)
        model = models[key]
        platt = sb.LogisticRegression(C=1,max_iter=1000).fit(
            model.decision_function(X(ca))[:,None],pnl[ca]>0)
        logs.append(dict(**record,chosen=key,slope=platt.coef_[0,0]))
        t,i = np.where(te)
        market_rate = ((pnl>0)&ca).sum(0)/ca.sum(0)
        frames.append(pd.DataFrame(dict(day=np.searchsorted(d['test_idx'],t),
            date=cal[t].strftime('%Y-%m-%d'),market=np.array(bt.MARKETS)[i],year=y,h=h,
            win=(pnl[te]>0).astype(int),net_bp=pnl[te]*1e4/bt.CAPITAL,
            pooled=(pnl[ca]>0).mean(),by_market=market_rate[i],
            raw=model.predict_proba(X(te))[:,1],
            calibrated=platt.predict_proba(model.decision_function(X(te))[:,None])[:,1])))
    return pd.concat(frames),pd.DataFrame(logs)


def batches(n,b):
    rng = np.random.default_rng(bt.SEED)
    for _ in range(100):
        starts = rng.integers(n,size=(100,(n+b-1)//b,1))
        yield (starts+np.arange(b)).reshape(100,-1)[:,:n]%n


def metrics(f):
    rows=[]
    for scope,g in [('all',f),('entry',f[f.entry]),('common',f[f.common]),
                    ('common_entry',f[f.common & f.entry])]:
        for h,z in g.groupby('h'):
            for label,s in [('total',z),*z.groupby('year'),*z.groupby('market')]:
                for kind in ('pooled','by_market','raw','calibrated'):
                    p,y=s[kind],s.win
                    bs=((p-y)**2).mean()
                    base=((s.pooled-y)**2).mean()
                    rows.append(dict(scope=scope,h=h,group=label,model=kind,n=len(s),
                        rate=y.mean(),mean=p.mean(),brier=bs,delta=bs-base,
                        skill=1-bs/base,logloss=log_loss(y,p,labels=[0,1]),
                        auc=roc_auc_score(y,p) if y.nunique()>1 else np.nan))
    return pd.DataFrame(rows)


def predict_ci(f,n):
    cols={}
    for scope,g in [('all',f),('entry',f[f.entry]),('common_entry',f[f.entry & f.common])]:
        for h,z in g.groupby('h'):
            for model in ['raw','calibrated']:
                for ref in ['pooled','by_market']:
                    diff=(z[model]-z.win)**2-(z[ref]-z.win)**2
                    cols[scope,h,model,ref]=np.stack([np.bincount(z.day,weights=diff,minlength=n),
                                                     np.bincount(z.day,minlength=n)])
    a=np.stack(list(cols.values()),axis=1)
    rows=[]
    for b in [20,40]:
        samples=[]
        for idx in batches(n,b):
            w=np.array([np.bincount(row,minlength=n) for row in idx])
            samples.append((w@a[0].T)/(w@a[1].T))
        low,high=np.quantile(np.vstack(samples),[.025,.975],axis=0)
        for j,(scope,h,m,r) in enumerate(cols):
            rows.append(dict(scope=scope,h=h,model=m,ref=r,block=b,
                diff=a[0,j].sum()/a[1,j].sum(),lo=low[j],hi=high[j]))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    d=bt.prepare_data()
    n=len(d['test_idx'])
    pred,logs=zip(*(fit(d,h) for h in H))
    pd.concat(logs).to_csv(OUT/'fits.csv',index=False)
    dec=pd.read_csv(sb.OUT/'decisions.csv')
    pure=dec[dec.strategy==sb.PURE].copy()
    sign=np.sign(pure.base)
    pure['entry']=pure.eligible & ~pure.liquidation & (sign*pure.target>np.maximum(0,sign*pure.held))
    f=pd.concat(pred).merge(pure[['date','market','entry','ml_pass','label','probability','raw_probability',
                                 'momentum_pass']],on=['date','market'],validate='m:1')
    f['common']=f.groupby(['day','market']).h.transform('size')==len(H)
    one=f[f.h==1]
    assert len(one)==1989
    for k,l in [('win','label'),('raw','raw_probability'),('calibrated','probability')]:
        np.testing.assert_allclose(one[k],one[l],atol=1e-6,rtol=0)
    f.drop(columns=['label','probability','raw_probability']).to_csv(OUT/'predictions.csv',index=False)
    metrics(f).to_csv(OUT/'metrics.csv',index=False)
    predict_ci(f,n).to_csv(OUT/'brier_intervals.csv',index=False)
    rows=[]
    z=one[one.entry]
    for group,s in [('total',z),*z.groupby('year'),*z.groupby('market')]:
        for rule in ['ml_pass','momentum_pass']:
            for flag,g in s.groupby(rule):
                rows.append(dict(group=group,rule=rule,passed=flag,n=len(g),days=g.day.nunique(),
                                 win=g.win.mean(),net_bp=g.net_bp.mean(),median_bp=g.net_bp.median()))
    pd.DataFrame(rows).to_csv(OUT/'entry.csv',index=False)
    from portfolio import evaluate
    evaluate(d,dec,batches)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
