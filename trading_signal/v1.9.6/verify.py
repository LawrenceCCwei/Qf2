"""Audit the frozen batch registry, event samples, selection and full-ledger attribution."""
from control import *
import numpy as np
import pandas as pd
import platform,sklearn
from resample import ALPHA,draw,training,key
from threadpoolctl import threadpool_limits
def get(name):return pd.read_csv(OUT/(name+'.csv'))
def validate():
    checked()
    j=Journal(RUN,FROZEN)
    done=j.s['done']
    assert set(['manual','stress','event_summary','setup','main','history'])<=done.keys()
    for part in ['manual','stress','event_summary']:
        for path,h in json.loads((RUN/(part+'_hashes.json')).read_text(encoding='utf8')).items():
            assert digest(ROOT/path)==h,path
    records=pd.DataFrame([json.loads(line) for line in (RUN/'heartbeats.jsonl').read_text().splitlines()])
    assert records[5].is_monotonic_increasing
    assert records[6].is_monotonic_increasing
    assert records[3].eq('commit').sum()==len(done)
    assert np.max(np.diff(records[6]))==1
    maxgap=records.groupby(1)[5].diff().max()
    assert maxgap<90
    n=int(get('event_stability').n.unique().item())
    assert len(get('event_draws'))==2*n and n%25==0
    keys={f'events_{b}_{i:05}' for b in [20,40] for i in range(1,n+1,25)}
    assert keys=={k for k in done if k.startswith('events_')}
    paths=get('interventions')
    assert len(paths)==210 and paths.id.is_unique and not paths.other.any() and not paths.rediverged.any()
    diff=get('daily_effects')
    a=get('decision_chain')
    assert len(a)==3021 and a.A.sum()==61 and a.B.sum()==61 and (a.A&a.B).sum()==53
    for tag,h in diff.groupby('period'):
        comp=get('stress_delta').query("period==@tag and scenario=='5bps'").iloc[0]
        np.testing.assert_allclose([h.net_pnl_pp.sum(),h.trading_cost_pp.sum(),h.es_delta_pp.sum(),
            h.NQ_es_pp.sum()+h.GC_es_pp.sum()],[comp.net,comp.cost,comp.es,comp.es],atol=1e-10)
        if tag=='history':
            for base,sgn in [('Chosen',-1),('Amount4',1)]:
                full=paths.query("kind=='episode' and base==@base")
                assert len(full)==44 and full.days.sum()==59 and full.affected_fills.sum()==97
                np.testing.assert_allclose(full.net_pp.sum(),sgn*comp.net,atol=1e-10)
    records=[]
    for tag in ['main','history']:
        data=training(tag)
        for block in [20,40]:
            batches=[key(tag,block,i) for i in range(1,10001,25)]
            assert set(batches)<=done.keys()
            samples=pd.concat([pd.read_csv(RUN/'batches'/(k+'.csv')) for k in batches],ignore_index=True)
            np.testing.assert_array_equal(samples.draw,np.repeat(np.arange(1,10001),3))
            np.testing.assert_array_equal(samples.alpha,np.tile(ALPHA,10000))
            assert samples.status.eq('ok').all()
            assert np.isfinite(samples[['mae','rmse','max_nq']]).all().all()
            for i in [1,1000,1376,10000]:
                raw=pd.DataFrame(draw(data,tag,block,i))
                frozen=samples[samples.draw==i]
                cols=['mean','mae','rmse','max_nq','selected','intercept']
                np.testing.assert_allclose(raw[cols],frozen[cols],rtol=1e-9,atol=1e-8)
            mae=samples.mae.values.reshape(-1,3)
            rmse=samples.rmse.values.reshape(-1,3)
            possible=(mae<mae[:,1:2])&(rmse<=rmse[:,1:2])
            possible[:,1]=True
            win=np.array(ALPHA)[np.argmin(np.where(possible,mae,np.inf),axis=1)]
            np.testing.assert_array_equal(np.repeat(win,3),samples.selected)
            for total in [1000,10000]:
                tab=get('selection_'+str(total)).query("period==@tag and block==@block")
                assert tab['count'].sum()==total
                for row in tab.itertuples():assert row.count==(win[:total]==row.alpha).sum()
                for alpha in ALPHA:
                    d=samples[(samples.draw<=total)&(samples.alpha==alpha)]
                    records.append(dict(period=tag,block=block,attempts=total,alpha=alpha,
                        completed=len(d),missing=total-len(d),ok=d.status.eq('ok').sum(),
                        nonconvergence=d.status.eq('nonconvergence').sum(),overflow=d.status.eq('overflow').sum(),
                        comparable=(win[:total]>0).sum(),ok_rate=d.status.eq('ok').mean()))
    details=dict(batch_count=len(done),max_recorded_gap_s=maxgap,seed=j.s['seed'],prior_hashes=[33,25],
        draws_per_cell=10000,paired_event_draws_per_block=n,refit_checks=16,attempts=40000,
        python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    return details,pd.DataFrame(records)
def run():
    with threadpool_limits(limits=1):
        details,status=validate()
    file=ROOT/'verification.json'
    if file.exists():
        for k,h in json.loads(file.read_text(encoding='utf8')).items():
            assert digest(ROOT/k)==h,k
        print('hashes verified')
    else:
        status.to_csv(OUT/'candidate_status.csv',index=False)
        save(OUT/'audit.json',details)
        files=[*OUT.iterdir(),*ROOT.glob('*.py'),*FROZEN[:2],RUN/'state.json',RUN/'sessions.jsonl',RUN/'heartbeats.jsonl']
        save(file,{p.relative_to(ROOT).as_posix():digest(p) for p in files})
    print(details)
if __name__=='__main__':run()
