from engine97 import *
def breakdown(records):
    result=[]
    for key,g in records.groupby(['period','mode','strategy']):
        for scope,a in [('all',g),('eligible',g[g.valid])]:
            for room,h in [('one',a[a.room==1]),('many',a[a.room>1])]:
                result.append(dict(period=key[0],mode=key[1],strategy=key[2],scope=scope,room_group=room,n=len(h),
                    no_score=(~h.has_score).sum(),short=h.delta.isna().sum(),nonpositive=(h.delta<=0).sum(),
                    proposed_partial=((h.used>0)&(h.used<h.room)).mean(),filled_partial=((h.filled>0)&(h.filled<h.room)).mean(),
                    **h[['room','raw','used','post','filled','fee']].sum().to_dict()))
    return result
def run():
    stats=[]
    for tag in TAGS:
        sim=Sim(load(tag),'test',load(tag+'_arrays'))
        b,g,p,r=load(tag+'_base')
        assert not (r.loc[r.room==1,'continuous']!=r.loc[r.room==1,'jump']).any()
        assert (r.block&(r.room==1)).sum()==(69 if tag=='history' else 84)
        groups=[r.assign(strategy='B1')];books=[b]
        for name in ['J1','C1']:
            a,q,pr,rec=sim.run(name,detail=True)
            groups.append(rec.assign(strategy=name));books.append(a)
        d=pd.concat(books).pivot(index='date',columns='strategy',values='net_pnl')/10000
        d['boundary']=d.J1-d.B1;d['partial']=d.C1-d.J1;d['total']=d.C1-d.B1
        err=(d.total-d.boundary-d.partial).abs().max()
        assert err<1e-10
        dump(tag+'_mechanism',d.reset_index())
        tab=pd.concat(groups).assign(mode='fixed',period=tag)
        stats.extend(breakdown(tab))
        dump(tag+'_stage_b',tab)
        log(f'B {tag} results_r2/{tag}_mechanism.csv，{len(r)} 個 B1 加碼機會，加法最大差 {err:.3g} pp。')
    dump('stage_b_summary',stats);digest('B')
    log('B 通過，下一步 C 先核單日標籤。')
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
