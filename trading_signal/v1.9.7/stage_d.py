from stage_a import attribute
from stage_b import breakdown
from engine97 import *
from prices import DATA
NAMES=['D','Q','V','B1','J1','C1','B1m','C1m','B1h','B5','C5']
PAIRS=['Q-D','B1-Q','B1-V','C1-B1','C1-V','J1-B1','C1-J1','B1m-B1','C1m-C1','B5-B1m','B5-B1h','B1h-B1m','B5-B1','B5-V','C5-C1m','C5-B5','C1m-B1m','C5-V','C5-B1','interaction']
def change(v,pair):
    if pair=='interaction':return (v['C5']-v['B5'])-(v['C1m']-v['B1m'])
    a,b=pair.split('-')
    return v[a]-v[b]
def tail(x):
    n=x.shape[-1]/20;k=int(n)
    y=np.partition(x,k,axis=-1)
    return -(y[...,:k].sum(axis=-1)+y[...,k]*(n-k))/n
def sharpe(x):
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.sqrt(252)*x.mean(-1)/x.std(axis=-1,ddof=1)
def stats(p):
    eq=100+np.cumsum(p)
    peak=np.maximum.accumulate(np.r_[100,eq])[1:]
    return dict(net=p.sum(),es=tail(p),sr=sharpe(p),mdd=100*np.max(1-eq/peak))
def stress(sim,b,vol,case):
    d=sim.d;ids=sim.idx
    x=b[POS].values.copy();partial=0
    if case=='1pct':
        for j in range(1,len(x)):
            new=x[j-1]+np.clip(x[j]-x[j-1],-vol[j],vol[j])
            partial+=int((new!=x[j]).sum())
            x[j]=new
    flow=abs(np.diff(x,axis=0))
    amount=np.where(flow==0,0,flow*sim.prices).sum(1)
    fee=amount*(.001 if case=='10bps' else .0005)
    pnl=np.r_[0,((x[:-1]*sim.dx).sum(1)-fee)/1e4]
    risk=np.sqrt(np.maximum(0,252*np.einsum('ij,ijk,ik->i',x,d['cov'][ids-1],x)))/1e4
    if case=='5bps':
        np.testing.assert_allclose(b.net_pnl,pnl*1e4,rtol=0,atol=1e-6)
        np.testing.assert_allclose(risk,b.prior_cov_risk*100,rtol=0,atol=1e-8)
    return dict(**stats(pnl),risk=risk.mean(),cost=fee.sum()/1e4,turnover_pct=amount.sum()/1e4,flat=(~x.any(1)).sum(),
        partial=partial,remaining=abs(x[-1]).sum(),end_risk=risk[-1])
def grid(tag,arrays,c):
    s=Sim(c,'match',arrays)
    ref=s.run('B1').prior_cov_risk.mean()*100
    rows=read(tag+'_Dgrid').to_dict('records')
    for name in NAMES[1:]:
        path=RUN/f'{tag}_grid_{name}.csv'
        if not path.exists():
            _,data=s.calibrate(name,ref)
            pd.DataFrame(data).to_csv(path,index=False)
        group=pd.read_csv(path)
        assert len(group)==(1 if name=='B1' else 40) and group.selected.sum()==1
        rows.extend(group.to_dict('records'))
        print(tag,name,'calibrated',flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==441
    dump(tag+'_grid',df)
    return df[df.selected].set_index('strategy').k.to_dict()
def evaluate(tag):
    c=load(tag)
    arrays=load(tag+'_all')
    chosen=grid(tag,arrays,c)
    sim=Sim(c,'test',arrays)
    dates=c['real']['calendar'][sim.idx].strftime('%Y-%m-%d')
    q=pd.read_csv(DATA/'daily.csv').pivot(index='date',columns='symbol',values='volume').reindex(dates)
    vol=np.floor(np.column_stack([q[['MNQ','MGC']].fillna(0).values,np.zeros(len(q))])*.01).astype(int)
    ledger=[];diag=[];attr=[];drop=[];metrics=[];cache={};orders=[]
    for mode in ['fixed','matched']:
        for name in NAMES:
            k=chosen[name] if mode=='matched' or name=='D' else .775
            key=(name,k)
            if key not in cache:
                b,goal,prop,rec=sim.run(name,k,detail=True)
                exclusions={}
                for i in [0,1]:
                    ex=sim.run(name,k,exclude=i)
                    assert not ex[POS[i]].any()
                    exclusions[M[i]]=stats(ex.net_pnl.values/1e4)
                cache[key]=(b,goal,prop,rec,exclusions)
            b,goal,prop,rec,exclusions=cache[key]
            if mode=='fixed':
                if name in ['B1','V','D','Q','B1m','C1m','B1h','B5','C5']:
                    a=read(tag+('_base' if name in ['B1','V','D','Q'] else '_horizon')).query('strategy==@name')
                    np.testing.assert_allclose(a.net_pnl,b.net_pnl,atol=1e-6,rtol=0)
                else:
                    x=read(tag+'_mechanism')
                    np.testing.assert_allclose(x[name]*1e4,b.net_pnl,atol=1e-6,rtol=0)
            meta=dict(mode=mode,period=tag,strategy=name,k=k)
            ledger.append(b.assign(mode=mode,k=k))
            attr.append(attribute(b).assign(**meta))
            for i in [0,1]:
                orders.append(pd.DataFrame(dict(**meta,date=dates[:-1],market=M[i],proposal=prop[:,i],target=goal[:,i],
                    fill=np.diff(b[POS[i]].values),held=b[POS[i]].values[:-1])))
            if not rec.empty:diag.append(rec.assign(**meta))
            for case in ['5bps','10bps','1pct']:metrics.append(dict(**meta,case=case,**stress(sim,b,vol,case)))
            for m,v in exclusions.items():drop.append(dict(**meta,exclude=m,**v))
            for y in sorted(set(b.date.str[:4])):
                drop.append(dict(**meta,exclude=y,**stats(b.loc[~b.date.str.startswith(y),'net_pnl'].values/1e4)))
            print(tag,mode,name,flush=True)
    for n,frame in [('ledger',ledger),('orders',orders),('attribution_all',attr),('opportunities',diag)]:dump(tag+'_'+n,pd.concat(frame))
    dump(tag+'_scaling',breakdown(pd.concat(diag)))
    dump(tag+'_exclude',drop);dump(tag+'_metrics',metrics)
    log(f'D {tag} 441 組倍率，22 條帳本，固定版重現誤差 ≤ 1e-6 USD，見 results_r2/{tag}_metrics.csv。')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for tag in TAGS:evaluate(tag)
        digest('D_ledger')
