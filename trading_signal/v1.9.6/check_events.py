"""Independent vector replay by date. Cache risk calculations only across identical holdings."""
from manual import limit,es
from baseline import *
from resample import COLS,key
from inputs import MARKETS

def run():
    with threadpool_limits(limits=1):
        d=bt.prepare_data()
        dd,x,idx,g,fit,e,*_=old.prepare(d,'history',WORK)
        tape=e.d
        use=g.usable&g.entry&g[old.v.prev.X].notna().all(axis=1)
        tr=g[(g.part=='train')&use&g.excess_delta.notna()]
        nd=g[g.part=='train'].day.nunique()
        days=tr.day.values-g.loc[g.part=='train','day'].min()
        X=tr[COLS].values
        head=g.loc[g.part=='match','day'].min()
        ev=pd.read_csv(OUT/'event_zero.csv')
        n=int(pd.read_csv(OUT/'event_stability.csv').n.iloc[0])
        assert n%25==0
        log_rows=[]
        for block in [20,40]:
            coefs=[];frames=[]
            for first in range(1,n+1,25):
                file=RUN/'batches'/(key('history',block,first)+'.csv')
                p=pd.read_csv(file)
                event=pd.read_csv(RUN/'batches'/f'events_{block}_{first:05}.csv.gz')
                frames.append(event)
                for number,group in p.groupby('draw'):
                    rng=np.random.default_rng([20261202,2,block,number])
                    starts=rng.integers(nd,size=int(np.ceil(nd/block)))
                    sample=np.add.outer(starts,np.arange(block)).ravel()[:nd]%nd
                    w=np.bincount(sample,minlength=nd)[days]
                    mu=w@X/w.sum()
                    sd=np.sqrt(w@((X-mu)**2)/w.sum())
                    sd[sd==0]=1
                    z=group.iloc[:2]
                    slopes=z[COLS].values/sd
                    const=np.log(z['mean'].values)+z.intercept.values-slopes@mu
                    coefs.append(np.column_stack([slopes,const]))
            event=pd.concat(frames,ignore_index=True)
            assert len(event)==64*n
            assert np.array_equal(event.date.values,np.tile(ev.date.values,n))
            assert np.array_equal(event.draw.values,np.repeat(np.arange(1,n+1),64))
            coeff=np.vstack(coefs)
            alerts=np.zeros((len(idx),2*n,2),bool)
            lookup={}
            for i,m in enumerate(MARKETS[:2]):
                h=g[use&g.market.eq(m)&~g.part.eq('train')]
                logpred=np.column_stack([h[COLS].values,np.ones(len(h))])@coeff.T
                pred=np.exp(logpred)
                days_scored=h.day.values
                j0=idx[0]
                fallback=np.quantile(pred[days_scored<j0],.8,axis=0)
                for j,t in enumerate(idx):
                    subset=ev.index[(ev.market==m)&(ev.date==tape['calendar'][t].strftime('%Y-%m-%d'))]
                    at=np.searchsorted(days_scored,t)
                    if at==len(days_scored) or days_scored[at]!=t:
                        assert not len(subset)
                        continue
                    window=pred[np.searchsorted(days_scored,t-252):at]
                    if len(window)<15:q=fallback
                    else:
                        lower,r=divmod(.8*(len(window)-1),1)
                        k=int(lower)
                        vals=np.partition(window,[k,min(k+1,len(window)-1)],axis=0)
                        q=vals[k] if not r else vals[k]*(1-r)+vals[k+1]*r
                    alerts[j,:,i]=pred[at]>=q
                    for r in subset:
                        sub=event.iloc[r::64]
                        for field,v in [('score',pred[at]),('cut',q),('flag',alerts[j,:,i])]:
                            np.testing.assert_allclose(sub[[field+'_01',field+'_10']].values.ravel(),v,rtol=1e-8,atol=1e-8)
                        lookup[j,i]=sub
                print(now(),block,m,'thresholds verified',flush=True)
            assert len(lookup)==64
            held=np.zeros((2*n,3),int)
            distinct=0
            for j,t in enumerate(idx[:-1]):
                candidate=e.target[t].astype(int)
                tradable=tape['eligible'][t]
                unit=np.maximum(abs(tape['mark'][t])*bt.MULT,tape['floor'][t])
                changes=tape['dollar_changes'][t-251:t+1]
                changes=changes[np.isfinite(changes).all(1)]
                # Collision-free encoding of two bounded signed positions and two flags.
                assert abs(held).max()<10000 and not held[:,2].any()
                code=((held[:,0]+10000)*20001+held[:,1]+10000)*4+2*alerts[j,:,0]+alerts[j,:,1]
                _,which,inv=np.unique(code,return_index=True,return_inverse=True)
                distinct+=len(which)
                possible=[]
                for row in which:
                    pos=held[row]
                    if not np.isfinite(unit).all():
                        possible.append(pos)
                        continue
                    q=candidate.copy()
                    for i in [0,1]:
                        s=np.sign(q[i])
                        aligned=max(0,s*pos[i])
                        if not (alerts[j,row,i] and tradable[i] and abs(q[i])>aligned and len(changes)>=180):continue
                        start=pos.copy()
                        start[i]=aligned*s
                        if es(changes@start+s*changes[:,i])>es(changes@start):q[i]=start[i]
                    qty=np.sign(q)*np.minimum(abs(q),np.floor(750000/unit)).astype(int)
                    if abs(qty)@unit>1500000:
                        qty=(qty*(1500000/(abs(qty)@unit))).astype(int)
                    final,_=limit(np.where(tradable,qty,pos),tradable,tape['cov'][t])
                    possible.append(final)
                target=np.stack(possible)[inv]
                after=np.where(tape['eligible'][t+1],target,held)
                if j==len(idx)-2:after[:]=0
                for i in [0,1]:
                    if (j,i) not in lookup:continue
                    sub=lookup[j,i]
                    fee_unit=max(abs(tape['close'][t+1,i])*bt.MULT[i],tape['floor'][t,i])
                    fill=after[:,i]-held[:,i]
                    fees=np.where(fill==0,0,abs(fill)*fee_unit*.0005)
                    for field,v in [('target',target[:,i]),('held',held[:,i]),('after',after[:,i]),('next_fill',fill),('cost',fees)]:
                        np.testing.assert_allclose(sub[[field+'_01',field+'_10']].values.ravel(),v,atol=1e-6,rtol=0)
                held=after
                if j%250==0:print(now(),block,j,distinct,flush=True)
            assert not held.any()
            log_rows.append(dict(block=block,n=n,paths=2*n,decision_days=len(idx)-1,
                distinct_date_states=distinct,event_checks=len(lookup)*2*n,final_flat=True))
        pd.DataFrame(log_rows).to_csv(OUT/'event_reconciliation.csv',index=False)
if __name__=='__main__':run()
