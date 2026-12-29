"""Read-only checks by default. Use --seal once, after completion of the independent replay."""
from core import *
from targets import audit, BATCH
import argparse, platform

def near(a,b):
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=0,equal_nan=False)

def simple(y):
    n=y.shape[-1]
    amount=n/20
    k=int(amount)
    z=np.sort(y,axis=-1)
    es=-(z[...,:k].sum(axis=-1)+z[...,k]*(amount-k))/amount
    return es,np.sqrt(252)*np.mean(y,axis=-1)/np.std(y,axis=-1,ddof=1)

def stress_audit(tag):
    hashes=json.loads((V97/'run_r2/D.json').read_text())
    for label in ['V','B1']:
        key=f'results_r2/{tag}_scores_{label}.csv'
        assert sha(V97/key)==hashes[key],key
    data=load(tag)
    d=data['real'];ids=data['ids']['test'];n=len(ids)
    calendar=d['calendar'][ids].strftime('%Y-%m-%d')
    q=pd.read_csv(DATA/'daily.csv').pivot(index='date',columns='symbol',values='volume')
    vol=q.reindex(calendar)[['MNQ','MGC']].fillna(0).to_numpy()//100
    ledger=read(tag+'_ledger')
    metrics=read(tag+'_metrics').set_index(['mode','strategy','case'])
    assert len(ledger)==12*n and len(metrics)==36 and metrics.index.is_unique
    grid=read(tag+'_grid')
    target=read(tag+'_calibration_days').prior_cov_risk.mean()*100
    near(grid.target,target)
    near(grid.residual,grid.risk-target)
    assert len(grid)==121 and grid.selected.sum()==4
    for name,g in grid.groupby('strategy'):
        u=g.iloc[np.lexsort((g.k,abs(g.residual).round(12)))[0]]
        assert u.selected and u.k==metrics.loc[('matched',name,'5bps'),'k']
    historical=read(tag+'_checks')
    assert len(historical)==8 and (historical.max_err<=1e-6).all()
    attribution=read('stages').query("period==@tag")
    assert not attribution.duplicated(['strategy','date']).any()
    near(attribution[['scaling_residual','integer','veto','limits','execution']].sum(axis=1),
         target-attribution.actual)
    linked=attribution.merge(ledger.query("mode=='dynamic'"),left_on=['strategy','fill'],
                             right_on=['strategy','date'],validate='one_to_one',how='left')
    near(linked.actual,100*linked.prior_cov_risk)
    assert len(linked)==len(read(tag+'_trace'))
    mark=d['mark'][ids,:2]*bt.MULT[:2]
    unit=np.maximum(abs(d['close'][ids[1:],:2])*bt.MULT[:2],d['floor'][ids[:-1],:2])
    cov=d['cov'][ids-1,:2,:2]
    for (mode,name),book in ledger.groupby(['mode','strategy']):
        assert book.date.tolist()==calendar.tolist() and not book.position_CL.any()
        requested=book[POS[:2]].values
        assert not requested[[0,-1]].any()
        for case in ['5bps','10bps','1pct']:
            pos=requested.copy()
            if case=='1pct':
                for i in range(1,n):
                    delta=pos[i]-pos[i-1]
                    pos[i]=pos[i-1]+np.sign(delta)*np.minimum(abs(delta),vol[i])
            flow=abs(np.diff(pos,axis=0))
            amount=np.where(flow>0,flow*unit,0).sum(axis=1)
            fee=amount/(1000 if case=='10bps' else 2000)
            p=np.r_[0,((np.diff(mark,axis=0)*pos[:-1]).sum(axis=1)-fee)*1.e-4]
            v=pos[:,0]**2*cov[:,0,0]+pos[:,1]**2*cov[:,1,1]+2*pos.prod(axis=1)*cov[:,0,1]
            risk=np.sqrt(np.maximum(v,0)*252)*1.e-4
            if case=='5bps':
                near(book.net_pnl,p*1e4)
                near(book.prior_cov_risk*100,risk)
            es,sr=simple(p)
            eq=100+np.cumsum(p)
            draw=100*(1-eq/np.maximum.accumulate(eq))
            r=metrics.loc[mode,name,case]
            for key,value in dict(net=p.sum(),es=es,sr=sr,mdd=draw.max(),risk=risk.mean(),
                    cost=fee.sum()/1e4,turnover_pct=amount.sum()/1e4,flat=(~pos.any(axis=1)).sum(),
                    partial=np.sum(pos!=requested),remaining=abs(pos[-1]).sum(),end_risk=risk[-1]).items():
                near(value,r[key])
            if case!='1pct':near(np.abs(risk-target).mean(),r.target_mae)
        state=read('regimes')
        state=state[(state.period==tag)&(state['mode']==mode)&(state.strategy==name)]
        assert len(state)==2 and state.n.sum()==n
        near(state.net.sum(),book.net_pnl.sum()/1e4)
        annual=read('annual')
        g=annual[(annual.period==tag)&(annual['mode']==mode)&(annual.strategy==name)]
        near(g.net,g.NQ+g.GC)
        near(g.net.sum(),state.net.sum())
    print(tag,'36 stress scenarios verified',flush=True)

def interval_audit(tag):
    ledger=read(tag+'_ledger')
    ci=read('intervals')
    ci=ci[ci.period==tag]
    assert len(ci)==128 and not ci.duplicated(['mode','pair','metric','block']).any()
    n=ledger.date.nunique()
    for length in (20,40):
        starts=np.random.default_rng(20261202).integers(n,size=(10000,int(np.ceil(n/length))))
        stats={}
        for (mode,name),g in ledger.groupby(['mode','strategy']):
            p=g.net_pnl.values/1e4
            r=g.prior_cov_risk.values*100
            acc=[]
            for group in np.array_split(starts,40):
                ix=np.concatenate([(x[:,None]+np.arange(length))%n for x in group.T],axis=1)[:,:n]
                y=p[ix]
                acc.append(np.column_stack([*simple(y),y.sum(axis=1),r[ix].mean(axis=1)]))
            stats[mode,name]=pd.DataFrame(np.concatenate(acc),columns=['es','sr','net','risk'])
        for row in ci[ci.block==length].itertuples():
            if row.mode=='dynamic-fixed':
                a,b=('dynamic',row.pair),('fixed',row.pair)
            else:
                a,b=[(row.mode,item) for item in row.pair.split('-')]
            v=(stats[a][row.metric]-stats[b][row.metric]).values
            near([row.lo,row.hi],np.percentile(v,[2.5,97.5]))
        print(tag,length,'64 intervals verified by full sorting',flush=True)

def check_draws():
    for key,value in json.loads((RUN/'target_inputs.json').read_text()).items():
        assert sha(ROOT/key)==value,key
    df=read('target_draws')
    n=int(df.draw.max())
    assert len(df)==2*n and n%10==0
    frames=[]
    for i in range(1,n+1,10):
        f=BATCH/f'{i:05}.csv'
        assert sha(f)==f.with_suffix('.sha256').read_text()
        x=pd.read_csv(f);audit(x,i);frames.append(x)
    pd.testing.assert_frame_equal(pd.concat(frames,ignore_index=True),df,rtol=0,atol=1e-10)
    for k in ['risk','es','sr','net','es10','sr10']:near(df[k],df['B1_'+k]-df['V_'+k])
    good=(abs(df.risk)<=.25)&(df.es<0)&(df.sr>=0)
    assert (df.point==good).all() and (df.robust==(good&(df.es10<0)&(df.sr10>=0))).all()
    for tag,h in df.groupby('period'):
        for row in read('target_quantiles').query('period==@tag').itertuples():
            near([row.lo,row.median,row.hi],np.percentile(h[row.metric],[2.5,50,97.5]))
        for row in read('target_frequency').query('period==@tag').itertuples():
            mask={'es_better':h.es<0,'sr_better':h.sr>=0,'point':h.point,'robust':h.robust,'balanced':abs(h.risk)<=.25}[row.metric]
            near([row.n,row.count,row.rate,row.mcse],[n,mask.sum(),mask.mean(),np.sqrt(mask.mean()*(1-mask.mean())/n)])
    print('paired target IDs',n,flush=True)
    return df

def reviews(df):
    a=read('reconciliation')
    assert len(a)>0 and len(a)%20==0 and a.max_error.max()<1e-8
    assert not a.duplicated(['period','draw']).any()
    latest={row[2]:row[4] for row in map(json.loads,(RUN/'review.jsonl').read_text().splitlines())}
    frames=[]
    for i in range(0,len(a)//2,10):
        path=RUN/'review'/f'{i:05}.csv'
        assert sha(path)==latest[i+10]
        frames.append(pd.read_csv(path))
    pd.testing.assert_frame_equal(pd.concat(frames,ignore_index=True),a,rtol=0,atol=1e-10)
    v=a.merge(df,on=['draw','period'],how='left',validate='one_to_one')
    near(v.target_x,v.target_y)
    assert a.groupby('draw').size().eq(2).all()
    for tag,h in df.groupby('period'):
        x=a[a.period==tag]
        near([h.target.min(),h.target.max()],[x.target.min(),x.target.max()])
    print('independent target paths',len(a)*2,flush=True)
    return len(a)*2

def verify():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seal',action='store_true')
    parser.add_argument('--preliminary',action='store_true')
    args=parser.parse_args()
    assert __debug__ and not (args.seal and args.preliminary)
    check()
    f=ROOT/'delivery.json'
    if f.exists():
        assert not args.seal,'The delivery is already sealed'
        for key,value in json.loads(f.read_text())['files'].items():
            assert sha(ROOT/key)==value,key
    a=read('independent')
    assert len(a)==24 and a.n.sum()==20856 and a.signals.sum()==6940
    assert a.position_errors.sum()==0 and a.max_usd.max()<1e-6
    df=check_draws()
    for tag in TAGS:
        stress_audit(tag)
        interval_audit(tag)
    if args.preliminary:return
    count=reviews(df)
    check()
    if args.seal:
        assert not list(OUT.glob('*.pending')) and not list(RUN.rglob('*.pending'))
        for key in ['README.md','RUNBOOK.md','PLAN.md']:assert (ROOT/key).exists()
        paths=[*ROOT.glob('*.py'),*ROOT.glob('*.md'),*OUT.glob('*.csv'),
               *RUN.glob('*.json'),*RUN.glob('*.jsonl'),*BATCH.glob('*.sha256'),*(RUN/'review').glob('*.csv')]
        files={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}
        start='2026-12-30T00:58:24+08:00';end=now()
        elapsed=datetime.datetime.fromisoformat(end)-datetime.datetime.fromisoformat(start)
        obj=dict(start=start,finish=end,wall_seconds=elapsed.total_seconds(),python=platform.python_version(),
                 pandas=pd.__version__,numpy=np.__version__,replayed=len(df)*2,independent_paths=count,files=files)
        with f.open('x',encoding='utf8') as stream:json.dump(obj,stream,indent=2)
        print('sealed',end,elapsed,len(files))
    print('All checks passed',flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Remove -O to run validation')
    with threadpool_limits(limits=1):verify()
