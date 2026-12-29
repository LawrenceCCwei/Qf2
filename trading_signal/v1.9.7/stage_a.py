from engine97 import *
def audit(tag,sim):
    rows=[];books=[]
    f=pd.read_csv(old.OLD/'results'/f'{tag}_ledger.csv').query("case=='micro2' and sizing=='fixed'")
    y=pd.read_csv(OLD/'results'/f'{tag}_ledger.csv')
    orders=pd.read_csv(OLD/'results'/f'{tag}_orders.csv')
    for name,prev in [('Q','Q'),('V','V'),('B1','Amount4')]:
        b,goal,prop,rec=sim.run(name,detail=True)
        books.append(b)
        for ver,df in [('194',f),('195',y)]:
            if ver=='195' and name=='Q':continue
            a=df[df.strategy==prev]
            assert a.date.tolist()==b.date.tolist()
            np.testing.assert_array_equal(a[POS],b[POS])
            row=dict(period=tag,strategy=name,version=ver,n=len(b))
            for col in ['gross_pnl','net_pnl','trading_cost']:
                err=abs(a[col].values-b[col].values)
                assert err.max()<=1e-6,(tag,name,col,err.argmax())
                row[col]=err.max()
            rows.append(row)
            if ver=='195':
                o=orders[orders.strategy==prev]
                j=o.day.values-sim.idx[0];i=o.market.map(dict(zip(M,range(3)))).values
                assert len(o)==goal.size
                np.testing.assert_array_equal(o.target,goal[j,i])
                np.testing.assert_array_equal(o.next_fill,np.diff(b[POS].values,axis=0)[j,i])
        if name=='B1':base=b,goal,prop,rec
    dump(tag+'_audit',rows)
    return base,books
def event(sim,base,t,markets):
    b,g,p,_=base
    alt,goal,prop,_=sim.run('B1',detail=True,release={t:markets})
    j=t-sim.idx[0]
    delta=alt[POS].values-b[POS].values
    fills=np.diff(delta,axis=0)
    net=alt.net_pnl.values-b.net_pnl.values
    cost=alt.trading_cost.values-b.trading_cost.values
    assert not delta[:j+1].any() and abs(net[:j+1]).max()<1e-6
    diff=delta.any(1)
    changed=np.flatnonzero(diff)
    pending=np.r_[(goal!=g).any(1),False]
    r=dict(period=sim.c['tag'],date=b.date[j],market='+'.join(M[i] for i in markets),day=t,
      proposed=bool((p[j]!=prop[j]).any()),target=bool(pending[j]),local_fill=bool(fills[j,list(markets)].any()),
      any_fill=bool(fills.any()),changed=bool(diff.any()),days=int(diff.sum()),first='',rejoin='',status='none',
      end=net.sum(),natural=np.nan)
    if len(changed):
        r['first']=b.date[changed[0]]
        k=next(i for i in range(changed[0]+1,len(b)) if not diff[i] and not pending[i])
        assert not diff[k:].any() and np.all(abs(net[k+1:])<=1e-6)
        r.update(rejoin=b.date[k],status='terminal' if k==len(b)-1 else 'natural')
        if k<len(b)-1:r['natural']=net[j+1:k+1].sum()
    for h in [1,3,5]:
        k=j+1+h
        d=net[j+1:k+1].sum() if k<len(b) else np.nan
        r['d'+str(h)]=d
        r['hold'+str(h)]=d+cost[k] if k<len(b) else np.nan
        r['terminal'+str(h)]=k==len(b)-1
    return r
def attribute(b):
    frames=[]
    for m in M[:2]:
        x=b['position_'+m].values
        y=np.r_[0,x[:-1]];cost=b['cost_'+m].values
        closed=np.maximum(0,abs(y)-np.maximum(0,np.sign(y)*x))
        denom=abs(x-y)
        prev=np.divide(closed,denom,out=np.zeros(len(b)),where=denom!=0)
        for s in [-1,0,1]:
            mask=np.sign(y)==s
            fees=cost*(prev*mask+(1-prev)*(np.sign(x)==s))
            gross=b['gross_pnl_'+m].values*mask
            frames.append(pd.DataFrame(dict(year=b.date.str[:4],market=m,side=s,days=mask.astype(int),
                gross=gross/1e4,cost=fees/1e4,net=(gross-fees)/1e4)))
    out=pd.concat(frames).groupby(['year','market','side']).sum().reset_index()
    np.testing.assert_allclose(out.net.sum(),b.net_pnl.sum()/1e4,atol=1e-9)
    return out
def stage():
    scope=pd.read_csv(ROOT/'blocked_universe.csv')
    for tag in TAGS:
        c=load(tag)
        arrays={m:thresholds(c,m,p) for m,p in [('B1',c['p']),('V',c['g'].vol)]}
        save(tag+'_arrays',arrays)
        sim=Sim(c,'test',arrays)
        base,books=audit(tag,sim)
        b,g,p,rec=base
        rec['date']=b.date.values[rec.day-sim.idx[0]]
        u=rec[rec.block]
        keys=scope[scope.period==tag]
        assert set(zip(keys.date,keys.market))==set(zip(u.date,u.market))
        assert (u.room==1).sum()==(69 if tag=='history' else 84)
        dump(tag+'_B1_opportunities',rec)
        match=Sim(c,'match',arrays)
        risk=match.run('B1').prior_cov_risk.mean()*100
        k,grid=match.calibrate('D',risk)
        dump(tag+'_Dgrid',grid)
        books.append(sim.run('D',k))
        dump(tag+'_base',pd.concat(books))
        dump(tag+'_attribution',pd.concat([attribute(a).assign(strategy=a.strategy.iloc[0]) for a in books]))
        save(tag+'_base',base)
        events=[]
        for t,z in u.groupby('day'):
            ids=z.i.tolist()
            single=[event(sim,base,t,[i]) for i in ids]
            events+=single
            if len(ids)==2:
                joint=event(sim,base,t,ids)
                for h in ['d1','d3','d5','end']:joint['interaction_'+h]=joint[h]-sum(x[h] for x in single)
                events.append(joint)
            if len(events)%25==0:print(tag,len(events),flush=True)
        a=pd.DataFrame(events)
        dump(tag+'_events',a)
        one=a[a.market.isin(M)]
        assert len(one)==len(keys) and len(a)-len(one)==(11 if tag=='history' else 4)
        assert one.d5.count()==(137 if tag=='history' else 114)
        log(f'A {tag} results_r2/{tag}_audit.csv、{tag}_base.csv、{tag}_events.csv，{len(a)} 路徑，最大帳本誤差 USD {read(tag+"_audit").iloc[:,4:].max().max():.3g}。')
    digest('A')
if __name__=='__main__':
    with threadpool_limits(limits=1):stage()
