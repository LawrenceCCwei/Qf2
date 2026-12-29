"""Collect completed refits. Draw zero is a mandatory baseline, not a draw."""
import argparse
import numpy as np
import pandas as pd
from inputs import ROOT,SEED,PERIODS


def collect(folder,out,n,blocks,labels=False):
    reference=pd.read_csv(out/'summary.csv')
    scores=pd.read_csv(out/'scores.csv')
    summaries=[]
    quantiles=[]
    raw=[]
    changes=[]
    cuts=[]
    for block in blocks:
        for tag in PERIODS:
            f=pd.read_csv(folder/f'{tag}_{block}.csv')
            assert len(f)>=n+1
            f=f.iloc[:n+1].copy()
            np.testing.assert_array_equal(f.draw,np.arange(n+1))
            assert f.period.eq(tag).all() and f.block.eq(block).all() and f.seed.eq(SEED).all()
            assert ('cut_NQ' in f)==labels
            assert np.isfinite(f.select_dtypes('number')).all().all()
            base=reference[reference.period==tag].set_index('strategy')
            pred=scores[(scores.period==tag)&(scores.scope=='all')&(scores.market=='pooled')].set_index('model')
            for key in ['net_sharpe','es95_pct','risk_pct','net_pct','cost_pct','drawdown_pct']:
                np.testing.assert_allclose(f[key][0],base.loc['P',key]-base.loc['V',key],atol=1e-9)
            for key,col in [('P','ml'),('V','vol')]:
                np.testing.assert_allclose(f[key+'_brier'][0],pred.loc[col,'brier'],atol=1e-8)
                np.testing.assert_allclose(f[key+'_es'][0],base.loc[key,'es95_pct'],atol=1e-9)
                np.testing.assert_allclose(f[key+'_sr'][0],base.loc[key,'net_sharpe'],atol=1e-9)
            np.testing.assert_allclose(f.es95_pct,f.P_es-f.V_es,atol=1e-9)
            np.testing.assert_allclose(f.net_sharpe,f.P_sr-f.V_sr,atol=1e-9)
            x=f.iloc[1:].copy()
            x['delta_brier']=x.P_brier-x.V_brier
            affordable=x.risk_pct.abs()<=.25
            better=x.es95_pct<0
            maintain=x.net_sharpe>=0
            joint=affordable&better&maintain
            info=dict(period=tag,block=block,draws=n)
            if labels:
                base_draws=pd.read_csv(out/'refit_draws.csv.gz')
                fixed=base_draws[(base_draws.period==tag)&(base_draws.block==block)&
                                 base_draws.draw.between(1,n)].set_index('draw')
                np.testing.assert_array_equal(x.draw,fixed.index)
                for m in ['NQ','GC','CL']:
                    q=x['cut_'+m].quantile([.025,.5,.975]).values
                    cuts.append(dict(**info,market=m,baseline=f.loc[0,'cut_'+m],lo=q[0],median=q[1],hi=q[2]))
                old=(fixed.es95_pct<0)&(fixed.risk_pct.abs()<=.25)&(fixed.net_sharpe>=0)
                changes.append(dict(**info,fixed_joint=old.mean(),new_joint=joint.mean(),
                    flip=(old.values!=joint.values).mean(),
                    es_direction_flip=((fixed.es95_pct.values<0)!=better.values).mean(),
                    median_abs_es_change=np.median(abs(fixed.es95_pct.values-x.es95_pct.values))))
            summaries.append(dict(**info,matched=affordable.mean(),es_lower=better.mean(),
                sr_not_lower=maintain.mean(),joint=joint.mean(),joint_count=joint.sum(),
                mc_se=np.sqrt(joint.mean()*(1-joint.mean())/n),brier_better=(x.delta_brier<0).mean(),
                V_paths_by_metrics=x[['V_es','V_sr']].drop_duplicates().shape[0]))
            for key in ['net_sharpe','es95_pct','risk_pct','net_pct','drawdown_pct','delta_brier']:
                lo,median,hi=x[key].quantile([.025,.5,.975])
                quantiles.append(dict(**info,metric=key,lo=lo,median=median,hi=hi))
            raw.append(f)
    s=pd.DataFrame(summaries)
    key='labels' if labels else 'refit'
    s.to_csv(out/(key+'_summary.csv'),index=False)
    pd.DataFrame(quantiles).to_csv(out/(key+'_quantiles.csv'),index=False)
    pd.concat(raw).to_csv(out/(key+'_draws.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
    if labels:
        pd.DataFrame(changes).to_csv(out/'labels_comparison.csv',index=False)
        pd.DataFrame(cuts).to_csv(out/'labels_thresholds.csv',index=False)
    print(s.round(5).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--draws',type=int,default=5000)
    parser.add_argument('--blocks',nargs='+',type=int,default=[20,40])
    parser.add_argument('--source')
    parser.add_argument('--resample-label',action='store_true')
    parser.add_argument('--out',default='results')
    opts=parser.parse_args()
    out=(ROOT/opts.out).resolve()
    assert ROOT in out.parents
    source=opts.source or ('work/labels' if opts.resample_label else 'work/refits')
    collect(ROOT/source,out,opts.draws,opts.blocks,opts.resample_label)
