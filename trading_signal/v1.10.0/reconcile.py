"""Verify every target seed and independently reprice complete B1/V paths for a deterministic subset."""
from independent import Reconstruction
from core import *
from targets import BATCH
def metric(x):
    y=np.sort(x)
    count=len(x)*.05
    k=int(count)
    return -(y[:k].sum()+(count-k)*y[k])/count,np.mean(x)*np.sqrt(252)/x.std(ddof=1)
def verify_pair(row,engine,target):
    discrepancies=[]
    def check_field(name,value):
        error=abs(value-row[name])
        assert error<1e-8,(name,value,row[name],row['period'],row['draw'])
        discrepancies.append(error)
    r={}
    for name in ['V','B1']:
        pos,prior,fee,gross,_=engine.book(name,.775,target)
        r[name]=prior
        pnl=(gross-fee)*.0001
        loss,sr=metric(pnl);loss10,sr10=metric((gross-2*fee)*.0001)
        for k,x in dict(es=loss,es10=loss10,sr=sr,sr10=sr10,risk=prior.mean(),mae=np.abs(prior-target).mean(),net=pnl.sum()).items():
            check_field(name+'_'+k,x)
    check_field('daily_gap',np.abs(r['B1']-r['V']).mean())
    return max(discrepancies)
def run(limit,deadline):
    check()
    df=read('target_draws')
    n=df.draw.max()
    assert n%10==0 and len(df)==2*n
    engines={};samples={};targets={}
    for j,tag in enumerate(TAGS):
        engines[tag]=Reconstruction(tag)
        samples[tag]=df[df.period==tag].set_index('draw',drop=False)
        ref=read(tag+'_calibration_days').prior_cov_risk.values*100
        targets[tag]={}
        for num in range(1,n+1):
            rng=np.random.default_rng(np.random.SeedSequence([20261202,j+1,num]))
            starts=rng.integers(len(ref),size=int(np.ceil(len(ref)/20)))
            counts=np.bincount((np.add.outer(starts,np.arange(20)).flatten()[:len(ref)]%len(ref)),minlength=len(ref))
            v=counts@ref/len(ref)
            assert abs(v-samples[tag].at[num,'target'])<1e-10
            targets[tag][num]=samples[tag].at[num,'target']
        for metric in ['es','sr','net','risk','es10','sr10']:
            a=samples[tag]
            np.testing.assert_allclose(a[metric],a['B1_'+metric]-a['V_'+metric],atol=1e-10,rtol=0)
    # Pre-defined extremes and first/last draw, then a uniform random permutation.
    ids=[1,n]
    for tag in TAGS:
        x=samples[tag].target;ids.extend([x.idxmax(),x.idxmin()])
    ids=list(dict.fromkeys(ids+list(np.random.default_rng(20261202).permutation(np.arange(1,n+1)))))
    folder=RUN/'review';folder.mkdir(exist_ok=True)
    log(f'All {2*n} targets and differences checked. Independent path reconciliation, limit {limit} IDs, cutoff {deadline}.')
    frames=[]
    for first in range(0,min(limit,n),10):
        path=folder/f'{first:05}.csv'
        if not path.exists():
            if deadline and now()>=deadline:break
            rows=[]
            for num in ids[first:first+10]:
                for tag in TAGS:
                    err=verify_pair(samples[tag].loc[num],engines[tag],targets[tag][num])
                    rows.append(dict(period=tag,draw=num,target=targets[tag][num],max_error=err))
            tmp=path.with_suffix('.pending')
            pd.DataFrame(rows).to_csv(tmp,index=False)
            os.replace(tmp,path)
        a=pd.read_csv(path)
        assert np.array_equal(a.draw,np.repeat(ids[first:first+10],2)) and a.max_error.max()<1e-8
        frames.append(a)
        with (RUN/'review.jsonl').open('a') as f:
            f.write(json.dumps([now(),os.getpid(),first+10,round(time.process_time(),2),sha(path)])+'\n')
        if first==0 or (first+10)%100==0:print(now(),first+10,flush=True)
    records=pd.concat(frames)
    assert not records.duplicated(['period','draw']).any()
    write('reconciliation',records)
    log(f'Independent replay verified {len(records)*2} paths, largest numeric discrepancy {records.max_error.max():.3g}.')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        run(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else None)
