"""Run v1.9.2 without modifying older snapshots."""
import argparse
from pathlib import Path
import json
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import ROOT,bt,sb,PERIODS,MARKETS,manifest,hashes,replay,thresholds
from risk import Engine,Scenarios,e_limits

CORE=['Q','M','F','R','E','V','P','S']


def context(d,tag,sc,cutoff=None):
    a,parts,f,checks,ref=replay(d,tag,cutoff)
    f=thresholds(f)
    training,limits=e_limits(d,parts['train'],a,sc)
    engine=Engine(d,a,f,sc,limits)
    match=parts['match']
    risk=sb.summary(engine.run(match,['P'],final=False)).loc['P','risk_pct']
    grid={k:lambda t,h,k=k:k*a[t] for k in np.arange(20,41)/40}
    fixed=sb.summary(sb.simulate(d,match,grid)).reset_index().rename(columns={'strategy':'multiplier'})
    fixed['P_risk_pct']=risk
    engine.mult=min(grid,key=lambda k:(round(abs(fixed.loc[fixed.multiplier==k,'risk_pct'].iloc[0]-risk),12),-k))
    fixed['selected']=fixed.multiplier==engine.mult
    tables={'baseline_check':checks,'training_scenarios':training,'e_threshold':limits,'match':fixed}
    return engine,parts,f,ref,tables


def simulate(d,tag,sc):
    eng,parts,f,ref,tables=context(d,tag,sc)
    idx=parts['test']
    b,o,a=eng.run(idx,CORE,detail=True)
    for name,oldname in [('Q','pure'),('M','momentum'),('F','usd_expand')]:
        keys=sb.POSITION+['net_pnl','trading_cost']
        np.testing.assert_allclose(b[b.strategy==name][keys],ref[ref.strategy==oldname][keys],rtol=0,atol=1e-6)
    # Q's feasible opportunities are defined without consulting future fills.
    q=o[o.strategy=='Q'][['day','market','increase']].rename(columns={'increase':'entry'})
    raw=f
    f=f[f.part=='test'].merge(q,how='left',on=['day','market'],validate='1:1')
    f['entry']=f.entry.eq(True)
    for k,key in [('P','ml252'),('V','vol252'),('F','ml_fixed')]:
        f['alert_'+k]=f['vol' if k=='V' else 'ml']>=f[key]
    summary=sb.summary(b).reset_index()
    tables.update(ledger=b,orders=o,scenario_audit=a,summary=summary,signals=f[
        'date day market i side usable high against vol_ratio vol20 loss_usd cut_usd dollar_event entry constant vol base ml ml_fixed ml252 ml126 ml63 vol252 vol126 vol63 ml252_warm vol252_warm alert_P alert_V alert_F'.split()])
    print(tag,summary.round(5).to_string(index=False),flush=True)
    return eng,idx,f,raw,tables


def future_test(d,tag,idx,f,tables):
    # Perturb all post-cutoff market arrays and re-run model fitting + policy.
    cut=idx[len(idx)//2]
    altered={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in d.items()}
    for k in ['mark','close','dollar_changes','features','trend252','v20','ewma','floor','sigma','trend60']:
        altered[k][cut+1:]*=1.17
    altered['cov'][cut+1:]*=1.17**2
    engine,parts,changed,_,_=context(altered,tag,Scenarios(altered),cut)
    changed=changed[(changed.part=='test')&(changed.day<=cut)]
    for k in ['ml','base','vol','ml252','vol252','ml_fixed','vol_ratio']:
        np.testing.assert_allclose(changed[k],f.loc[f.day<=cut,k],atol=1e-12,rtol=0,equal_nan=True)
    _,o,_=engine.run(parts['test'],CORE,detail=True)
    for k in ['target','proposed','held']:
        orig=tables['orders']
        np.testing.assert_array_equal(orig.loc[orig.day<=cut,k],o.loc[o.day<=cut,k])
    return pd.DataFrame([dict(cutoff=d['calendar'][cut],checked_scores=len(changed),
                              checked_targets=(o.day<=cut).sum(),future_factor=1.17,passed=True)])


def run(out,core=False):
    out=out.resolve()
    if out==ROOT or ROOT not in out.parents:
        raise ValueError('Choose a separate output directory under v1.9.2')
    out.mkdir(exist_ok=True,parents=True)
    before=manifest(out)
    d=bt.prepare_data()
    sc=Scenarios(d)
    results={}
    for tag in PERIODS:
        start=perf_counter()
        eng,idx,f,raw,tables=simulate(d,tag,sc)
        if not core:
            from evaluation import evaluate
            from diagnostics import followup
            from postcap import joint
            from nested import audit_features
            from interventions import intervention
            tables.update(evaluate(d,eng,idx,f,tables))
            tables['future_test']=future_test(d,tag,idx,f,tables)
            tables.update(followup(d,idx,eng,f,raw,tables))
            tables.update(joint(d,idx,eng,tables))
            tables.update(audit_features(raw,idx,eng,tables))
            tables.update(intervention(d,idx,eng,tables))
        for name,frame in tables.items():
            results.setdefault(name,[]).append(frame.assign(period=tag))
        print(tag,'elapsed',round(perf_counter()-start,2),flush=True)
    for name,values in results.items():
        pd.concat(values,ignore_index=True).to_csv(out/(name+'.csv'),index=False)
    if not core:
        from evaluation import plots
        plots(out)
    assert hashes()==before
    print('Verified original file hashes',len(before))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--core',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output,args.core)
