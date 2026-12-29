from engine97 import *
import re
def validate():
    for stage in ['inputs','A','A_done','B','C','D_ledger','D']:
        base=ROOT.parents[1] if stage=='inputs' else ROOT
        for k,v in json.loads((RUN/(stage+'.json')).read_text()).items():
            assert sha(base/k)==v,(stage,k)
    old.check()
    assert len(read('original_engine_check'))==30
    for tag in TAGS:
        grid=read(tag+'_grid')
        sel=grid[grid.selected].set_index('strategy')
        assert len(grid)==441 and len(sel)==11
        for m,d in grid.groupby('strategy'):
            assert sel.loc[m,'k']==min(d.itertuples(),key=lambda x:(round(abs(x.residual),12),x.k)).k
        orders=read(tag+'_orders')
        assert not orders.duplicated(['mode','strategy','date','market']).any()
        x=read(tag+'_ledger')
        a=read(tag+'_attribution_all')
        metrics=read(tag+'_metrics')
        assert len(x)==22*(1007 if tag=='history' else 731)
        for (mode,name),h in x.groupby(['mode','strategy']):
            assert h.date.is_unique and h.date.is_monotonic_increasing
            assert not h.position_CL.any()
            assert not h[POS].iloc[[0,-1]].values.any()
            if mode=='matched':assert h.k.eq(sel.loc[name,'k']).all()
            o=orders[(orders['mode']==mode)&(orders.strategy==name)]
            for m in M[:2]:
                sub=o[o.market==m]
                np.testing.assert_array_equal(sub.fill,np.diff(h['position_'+m]))
            z=a[(a['mode']==mode)&(a.strategy==name)]
            u=metrics[(metrics['mode']==mode)&(metrics.strategy==name)].set_index('case')
            p=h.net_pnl.values/1e4
            w=np.clip(len(p)*.05-np.arange(len(p)),0,1)
            for val,ref in [(p.sum(),z.net.sum()),(p.sum(),u.net['5bps']),(u.net['10bps'],p.sum()-z.cost.sum()),
                            (-np.sort(p)@w/w.sum(),u.es['5bps']),(p.mean()/p.std(ddof=1)*np.sqrt(252),u.sr['5bps'])]:
                assert abs(val-ref)<1e-8,(tag,name,val,ref)
        events=read(tag+'_events')
        assert (events.local_fill==events.changed).all()
        for _,z in events.groupby('day'):
            if len(z)>1:assert len(z)==3
        primary=read('decision')
        assert len(primary)==38
        assert len(read('intervals'))==320
    assert not read('intervals').invalid.any()
    print('PASS: inputs, checkpoints, grids, paired intervals, 44 books, attribution and fees')
if __name__=='__main__':
    validate()
    file=ROOT/'verification.json'
    if file.exists():
        for p,h in json.loads(file.read_text()).items():assert sha(ROOT/p)==h,p
        print('Delivery verified')
    elif '--seal' in sys.argv:
        for p in [ROOT/'README.md',ROOT/'RUNBOOK.md']:
            for name in re.findall(r'\]\(([^)#]+)',p.read_text(encoding='utf8')):
                assert name.startswith('https://') or (ROOT/name).exists(),name
        files=[*ROOT.glob('*.md'),*ROOT.glob('*.py'),*RUN.glob('*.json'),*OUT.glob('*.csv'),ROOT/'blocked_universe.csv']
        file.write_text(json.dumps({p.relative_to(ROOT).as_posix():sha(p) for p in files},indent=2))
        print(len(files),'hashes')
