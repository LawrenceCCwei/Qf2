"""Independently recompute matching scores from stored coefficients and date multiplicities."""
from control import *
import pandas as pd
import numpy as np
from resample import COLS,ALPHA,key
from threadpoolctl import threadpool_limits
def run():
    report=[]
    with threadpool_limits(limits=1):
        for tag,code in [('main',1),('history',2)]:
            g=pd.read_csv(RUN/(tag+'.csv'))
            a=g[(g.part=='train')&g.valid]
            b=g[(g.part=='match')&g.valid]
            y=a.excess_delta.clip(lower=0).values
            x=a[COLS].values
            mx=b[COLS].values
            my=b.excess_delta.clip(lower=0).values
            dates=g[g.part=='train'].day.unique()
            n=len(dates)
            which=np.searchsorted(dates,a.day)
            for block in [20,40]:
                clock=time.monotonic()
                delta=np.zeros(4); balance=np.zeros(3)
                for start in range(1,10001,25):
                    path=RUN/'batches'/(key(tag,block,start)+'.csv')
                    z=pd.read_csv(path)
                    for j in range(25):
                        seed=np.random.SeedSequence([20261202,code,block,start+j])
                        rng=np.random.Generator(np.random.PCG64(seed))
                        begins=rng.integers(0,n,size=int(np.ceil(n/block)))
                        ix=(np.add.outer(begins,np.arange(block))%n).ravel()[:n]
                        w=np.bincount(ix,minlength=n)[which]
                        denom=w.sum()
                        center=w@x/denom
                        sd=np.sqrt(w@((x-center)**2)/denom)
                        sd[sd==0]=1.
                        mu=w@y/denom
                        group=z.iloc[j*3:j*3+3]
                        assert np.all(group.n.values==denom) and np.all(group.positive.values==w@(y>0))
                        co=group[COLS].values.T
                        base=group.intercept.values
                        fit=np.exp(((x-center)/sd)@co+base)
                        balance=np.maximum(balance,abs((w@fit)/denom-1))
                        pred=mu*np.exp(((mx-center)/sd)@co+base)
                        err=pred-my[:,None]
                        observed=np.column_stack([np.repeat(mu,3),abs(err).mean(0),np.sqrt((err**2).mean(0)),pred[b.market.values=='NQ'].max(0)])
                        ref=group[['mean','mae','rmse','max_nq']].values
                        assert np.allclose(observed,ref,atol=1e-8,rtol=1e-9)
                        delta=np.maximum(delta,np.max(abs(observed-ref)/(1+abs(ref)),axis=0))
                    if (start+24)%1000==0:
                        print(now(),tag,block,start+24,round(time.monotonic()-clock,2),flush=True)
                for alpha,resid in zip(ALPHA,balance):
                    report.append(dict(period=tag,block=block,alpha=alpha,verified=10000,
                        max_abs_balance=resid,**dict(zip(['scale_err','mae_err','rmse_err','max_nq_err'],delta))))
    tab=pd.DataFrame(report)
    print(tab.round(8).to_string(index=False))
    tab.to_csv(OUT/'fit_reconciliation.csv',index=False)
if __name__=='__main__':run()
