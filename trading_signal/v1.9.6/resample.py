"""Training-date resampling. Matching labels alone determine alpha."""
from control import *
import warnings, argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
COLS='vol20 NQ GC CL q_budget limit aligned room'.split()
ALPHA=[.01,.1,1.]
def training(tag):
    g=pd.read_csv(RUN/(tag+'.csv'))
    tr=g[g.part=='train']
    m=g[(g.part=='match')&g.valid]
    dates=tr.day.unique()
    assert np.all(np.diff(dates)==1)
    assert (tr.groupby('day').size()==3).all()
    # Only these three previously identified cases are scored after model selection.
    cases=g[(g.part=='test')&g.market.eq('NQ')&g.date.isin(['2022-01-26','2022-01-28','2022-04-29'])]
    return (tr[COLS].values,tr.excess_delta.clip(lower=0).values,tr.valid.values,
            m[COLS].values,m.excess_delta.clip(lower=0).values,m.market.eq('NQ').values,
            cases[COLS].values,len(dates))

def draw(data,tag,block,number):
    tx,y,valid,mx,v,nq,cases,n=data
    rng=np.random.default_rng([20261202,1 if tag=='main' else 2,block,number])
    days=(rng.integers(n,size=((n+block-1)//block,1))+np.arange(block)).ravel()[:n]%n if number else np.arange(n)
    ii=(days[:,None]*3+np.arange(3)).ravel()
    ii=ii[valid[ii]]
    scale=y[ii].mean() if len(ii) else 0
    rows=[]; models={}
    if scale>0:
        z=StandardScaler()
        X=z.fit_transform(tx[ii])
        M=z.transform(mx)
    for alpha in ALPHA:
        r=dict(period=tag,block=block,draw=number,alpha=alpha,n=len(ii),positive=int((y[ii]>0).sum()),mean=scale,status='ok',mae=np.nan,rmse=np.nan,max_nq=np.nan)
        rows.append(r)
        if not scale>0:
            r['status']='zero_mean'
            continue
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try:
                lr=PoissonRegressor(alpha=alpha,max_iter=1000).fit(X,y[ii]/scale)
                p=lr.predict(M)*scale
                r.update(intercept=lr.intercept_,iterations=lr.n_iter_,**dict(zip(COLS,lr.coef_)))
                if not np.isfinite(p).all() or any('overflow' in str(a.message) for a in w):
                    r['status']='overflow'
                elif lr.n_iter_>=1000 or any(issubclass(a.category,ConvergenceWarning) for a in w):
                    r['status']='nonconvergence'
                else:
                    r.update(mae=abs(p-v).mean(),rmse=np.sqrt(((p-v)**2).mean()),max_nq=p[nq].max())
                    if np.isfinite(r['rmse']):models[alpha]=lr
                    else:r['status']='overflow'
            except (FloatingPointError,OverflowError):
                r['status']='overflow'
    base=rows[1]
    if .1 not in models or len(models)<2 or not (v>0).any():
        selected=-1.
    else:
        candidates=[r for r in rows if r['status']=='ok' and r['mae']<base['mae'] and r['rmse']<=base['rmse']]
        selected=min(candidates,key=lambda a:(a['mae'],abs(a['alpha']-.1)))['alpha'] if candidates else .1
    for r in rows:
        r['selected']=selected
        if len(cases) and r['status']=='ok':
            with np.errstate(over='ignore'):
                post=models[r['alpha']].predict(z.transform(cases))*scale
            for key,a in zip(['jan26','jan28','apr29'],post):r[key]=a
    return rows

def check_zero(tag,rows):
    ref=pd.read_csv(SRC/(tag+'_selection.csv')).iloc[1:]
    df=pd.DataFrame(rows)
    np.testing.assert_allclose(df[['mae','rmse']],ref[['mae','rmse']],atol=1e-7,rtol=0)
    assert df.selected.eq(.01 if tag=='history' else .1).all()
    if tag=='history':
        s=pd.read_csv(SRC/'history_signals.csv')
        ix=s.market.eq('NQ')&s.date.isin(['2022-01-26','2022-01-28','2022-04-29'])
        np.testing.assert_allclose(df[['jan26','jan28','apr29']].values[:2],s.loc[ix,['selected','original']].values.T,rtol=1e-8)
def key(tag,b,n):return f'fit_{tag}_{b}_{n:05}'
def run(limit):
    start=time.monotonic()
    with stage('訓練日期同步重抽 '+str(limit),'彙整選擇比例與失敗') as c,threadpool_limits(limits=1):
        data={t:training(t) for t in ['main','history']}
        for t in data:
            z=draw(data[t],t,20,0)
            check_zero(t,z)
            pd.DataFrame(z).to_csv(OUT/(t+'_zero.csv'),index=False)
        counts={(t,b):np.zeros(3,int) for t in data for b in (20,40)}
        for begin in range(1,limit+1,25):
            for t in data:
                for block in [20,40]:
                    label=key(t,block,begin)
                    if c.has(label):
                        selected=pd.read_csv(RUN/'batches'/(label+'.csv')).drop_duplicates('draw').selected
                        counts[t,block]+=np.array([(selected==k).sum() for k in ALPHA])
                        continue
                    rows=[]
                    for i in range(begin,begin+25):
                        rows.extend(draw(data[t],t,block,i))
                    df=pd.DataFrame(rows)
                    selected=df.drop_duplicates('draw').selected
                    counts[t,block]+=np.array([(selected==k).sum() for k in ALPHA])
                    assert len(df)==75 and not df.duplicated(['draw','alpha']).any()
                    assert df.selected.isin([-1,*ALPHA]).all()
                    dest=RUN/'batches'/(label+'.csv')
                    tmp=dest.with_suffix('.pending')
                    df.to_csv(tmp,index=False)
                    os.replace(tmp,dest)
                    c.commit(label,[dest],label+' 完成')
            if begin==1 or (begin+24)%500==0:
                print('attempts per cell',begin+24,'elapsed',round(time.monotonic()-start,1),flush=True)
            n=begin+24
            if n>=1000 and n%500==0:
                p=np.stack(list(counts.values()))/n
                if np.sqrt(p*(1-p)/n).max()<=.005:return n
        return limit
def summarize(limit):
    summaries=[];detail=[]
    for tag in ['main','history']:
        for block in [20,40]:
            a=pd.concat([pd.read_csv(RUN/'batches'/(key(tag,block,b)+'.csv')) for b in range(1,limit+1,25)],ignore_index=True)
            s=a.drop_duplicates('draw').selected
            assert len(s)==limit and len(a)==3*limit and not a.duplicated(['draw','alpha']).any()
            assert (a.groupby('draw').selected.nunique()==1).all()
            for k in [*ALPHA,-1]:
                p=s.eq(k).mean()
                summaries.append(dict(period=tag,block=block,alpha=k,n=limit,count=s.eq(k).sum(),rate=p,
                    mcse=np.sqrt(p*(1-p)/limit),conditional=s[s>0].eq(k).mean() if k>0 else np.nan))
            for k,g in a.groupby('alpha'):
                for col in ['max_nq']+(['jan26','jan28','apr29'] if tag=='history' else []):
                    x=g.loc[g.status.eq('ok'),col]
                    y=x[np.isfinite(x)]
                    detail.append(dict(period=tag,block=block,alpha=k,scope=col,attempts=len(g),
                        failed=(g.status!='ok').sum(),nonfinite=(~np.isfinite(x)).sum(),median=y.median(),
                        p95=y.quantile(.95),p99=y.quantile(.99),maximum=y.max()))
    ss=pd.DataFrame(summaries)
    ss.to_csv(OUT/f'selection_{limit}.csv',index=False)
    pd.DataFrame(detail).to_csv(OUT/f'extremes_{limit}.csv',index=False)
    print(ss.round(5).to_string(index=False))
if __name__=='__main__':
    n=int(sys.argv[1])
    assert 1000<=n<=10000 and n%25==0
    summarize(run(n))
