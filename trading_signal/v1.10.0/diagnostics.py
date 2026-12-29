"""Post-plan accounting diagnostics. No signal or threshold optimization."""
from core import *
from independent import risk, capped

def diagnose():
    check()
    stages=[]; events=[]; releases=[]
    for tag in TAGS:
        c,a=context(tag); s=Replay(c,'test',a)
        d=s.d
        b=read(tag+'_ledger').query("mode=='dynamic'")
        trace=read(tag+'_trace')
        for name in NAMES:
            g=b[b.strategy==name].reset_index(drop=True)
            holds=g[POS].values
            offset=0
            for j,t in enumerate(s.idx[:-1]):
                h=holds[j]
                cov=d['cov'][t]
                def measure(z):
                    return risk(z,cov)
                T=g.target[j]
                ok=d['eligible'][t]
                if not np.isfinite(np.maximum(abs(d['mark'][t])*bt.MULT,d['floor'][t])).all():
                    assert np.array_equal(h,holds[j+1])
                    offset+=1
                    continue
                rec=[]
                z=s.adjust(name,t,h,T,rec)
                raw=s.raw[t]
                ref=np.r_[rec[0]['after_gate_NQ'],rec[0]['after_gate_GC'],0.]
                mult=rec[0]['factor']
                cont=np.where(ok,ref*mult,h)
                rounded=cont.astype(int)
                final=capped(d,t,h,z)
                actual=holds[j+1]
                assert np.array_equal(actual,np.where(d['eligible'][t+1],final,h) if j+2<len(g) else np.zeros(3))
                y=np.array([T,*map(measure,[cont,rounded,z,final,actual])])
                assert abs(y[-1]-g.prior_cov_risk[j+1]*100)<1e-8
                stages.append(dict(period=tag,strategy=name,date=g.date[j],fill=g.date[j+1],target=T,actual=y[-1],
                    lead_gap=T-y[-1],upper_bound=rec[0]['up_cap'],zero=measure(ref)==0,
                    **dict(zip(['scaling_residual','integer','veto','limits','execution'],-np.diff(y)))))
                if name!='B1':continue
                # Compare both cutoffs against the same B1 holdings and proposed vector, at each check.
                for phase,x in [('first',raw),('second',rounded)]:
                    old_mask=s.gate('B1',t,h,x);new_mask=s.gate('P85',t,h,x)
                    assert not (new_mask&~old_mask).any()
                    for i in [0,1]:
                        side=int(np.sign(x[i]))
                        r=int(abs(x[i]))-max(0,side*h[i])
                        if r!=1 or not ok[i] or not np.isfinite(a['B1'][t,i,:2]).all():continue
                        if s.sc.assess(t,h,i,side,int(abs(x[i])))['delta']<=0:continue
                        events.append(dict(period=tag,date=g.date[j],market=M[i],phase=phase,
                                           B1=old_mask[i],P85=new_mask[i],relaxed=old_mask[i] and not new_mask[i]))
                # Joint effect at identical B1 state after both gates, limits and execution.
                alternative=capped(d,t,h,s.adjust('P85',t,h,T))
                other=np.where(d['eligible'][t+1],alternative,h) if j+2<len(g) else np.zeros(3,int)
                for i in np.flatnonzero(other!=actual):
                    releases.append(dict(period=tag,date=g.date[j],fill=g.date[j+1],market=M[i],held=h[i],
                                B1=actual[i],P85=other[i],change=abs(other[i])-abs(actual[i])))
            assert len(g)-1-offset==(trace.strategy==name).sum()
    f=pd.DataFrame(stages)
    cols=['scaling_residual','integer','veto','limits','execution']
    np.testing.assert_allclose(f[cols].sum(axis=1),f.lead_gap,atol=1e-10)
    write('stages',f)
    u=f.groupby(['period','strategy'])[['lead_gap',*cols]].mean()
    u['n']=f.groupby(['period','strategy']).size()
    write('stage_means',u.reset_index())
    print(u.round(5).to_string())
    e=pd.DataFrame(events)
    write('common',e)
    write('same_state_changes',releases)
    print(e.groupby(['period','phase']).agg(n=('B1','size'),old=('B1','sum'),new=('P85','sum'),released=('relaxed','sum')))
    print(pd.DataFrame(releases).groupby('period').change.agg(['size','sum']))
    log('Finished ex-post risk decomposition and P85 same-state checks. No policy changes.')
if __name__=='__main__':
    with threadpool_limits(limits=1):diagnose()
