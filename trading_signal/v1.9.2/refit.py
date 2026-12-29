"""Supplement: perturb training dates only. Do not pick parameters on the test.
A fixed event definition and fixed Q95/feature histories isolate classifier
estimation uncertainty. Optional label experiment recomputes training cutoffs.
"""
import argparse
from time import perf_counter
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inputs import bt,sb,ROOT,SEED,PERIODS,old,StandardScaler,LogisticRegression,replay,thresholds
from risk import Engine,Scenarios


def batch(d,tag,seed,n,block,path,resample_label=False):
    start=perf_counter()
    target,parts,f,_,_=replay(d,tag)
    train=f.part.eq('train')&f.dollar_event.notna()
    use=f.usable&~f.part.eq('train')
    idx=parts['test']
    test=f.part.eq('test')&f.dollar_event.notna()
    y=f.loc[train,'dollar_event'].values
    outcome=f.loc[test,'dollar_event'].values
    loss=f.loc[train,'loss_usd'].to_numpy()
    market=f.loc[train,'i'].to_numpy(dtype=int)
    test_market=f.loc[test,'i'].to_numpy(dtype=int)
    test_loss=f.loc[test,'loss_usd'].to_numpy()
    dates=parts['train']
    count=len(dates)
    fitted={}
    for model,cols in [('ml',old.GROUPS['expand'][0]),('vol',['vol20',*bt.MARKETS])]:
        fitted[model]=(f.loc[train,cols].to_numpy(),f.loc[use,cols].to_numpy())
    sc=Scenarios(d)
    dummy=pd.DataFrame(dict(enabled=[False]*3,p80=[0]*3))
    engine=Engine(d,target,thresholds(f),sc,dummy)
    out=path/f'{tag}_{block}.csv'
    saved=pd.read_csv(out) if out.exists() else pd.DataFrame()
    if len(saved):
        assert np.array_equal(saved.draw.values,np.arange(len(saved)))
        assert saved.seed.eq(seed).all()
        assert ('cut_NQ' in saved)==resample_label
        assert saved.period.eq(tag).all() and saved.block.eq(block).all()
        assert not saved.isna().any().any()
    elapsed=perf_counter()
    for draw in range(len(saved),n+1):
        rng=np.random.default_rng([seed,block,draw,dates[0]])
        if draw:
            draws=(rng.integers(count,size=((count+block-1)//block,1))+np.arange(block)).ravel()[:count]%count
            weight=np.bincount(draws,minlength=count)[f.loc[train,'day'].to_numpy()-dates[0]]
        else:
            weight=np.ones(len(y))
        row=dict(draw=draw,period=tag,block=block,seed=seed)
        if resample_label:
            cuts=np.array([np.quantile(np.repeat(loss[market==i],weight[market==i].astype(int)),.9)
                           for i in range(3)])
            y=(loss>cuts[market]).astype(float)
            outcome=(test_loss>cuts[test_market]).astype(float)
            row.update({'cut_'+key:value for key,value in zip(bt.MARKETS,cuts)})
            if draw==0:
                np.testing.assert_array_equal(y,f.loc[train,'dollar_event'])
                np.testing.assert_array_equal(outcome,f.loc[test,'dollar_event'])
        for model,name in [('ml','P'),('vol','V')]:
            train_x,eval_x=fitted[model]
            ss=StandardScaler().fit(train_x,sample_weight=weight)
            lr=LogisticRegression(C=.1,max_iter=1000).fit(ss.transform(train_x),y,sample_weight=weight)
            pred=lr.predict_proba(ss.transform(eval_x))[:,1]
            if draw==0:
                np.testing.assert_allclose(pred,f.loc[use,model],atol=2e-6,rtol=0)
            f.loc[use,model]=pred
            ix=f.part.ne('train')
            scores=f.loc[ix,model].values.reshape(-1,3)
            rolling=pd.DataFrame(scores).shift().rolling(252,min_periods=126).quantile(.8).to_numpy()
            threshold=np.where(np.isfinite(rolling),rolling,
                               np.nanquantile(scores[:len(parts['match'])],.8,axis=0))
            engine.flags[name][idx]=(scores>=threshold)[-len(idx):]
            row[name+'_brier']=np.mean((f.loc[test,model].to_numpy()-outcome)**2)
        ledger=engine.run(idx,['P','V'])
        stats=sb.summary(ledger)
        for key in ['net_sharpe','es95_pct','risk_pct','net_pct','cost_pct','drawdown_pct']:
            row[key]=stats.loc['P',key]-stats.loc['V',key]
        for k in ('P','V'):
            row[k+'_es']=stats.loc[k,'es95_pct']
            row[k+'_sr']=stats.loc[k,'net_sharpe']
        pd.DataFrame([row]).to_csv(out,index=False,mode='a',header=draw==0)
        if draw in (0,10,n) or draw%100==0:
            print(tag,draw,'total',round(perf_counter()-start,2),'avg seconds',round((perf_counter()-elapsed)/(draw+1-len(saved)),3),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--draws',type=int,default=1000)
    parser.add_argument('--block',type=int,default=20)
    parser.add_argument('--period',choices=['both',*PERIODS],default='both')
    parser.add_argument('--output')
    parser.add_argument('--resample-label',action='store_true')
    args=parser.parse_args()
    path=(ROOT/(args.output or ('work/labels' if args.resample_label else 'work/refits'))).resolve()
    assert ROOT in path.parents
    path.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        data=bt.prepare_data()
        for tag in PERIODS:
            if args.period in ('both',tag):
                batch(data,tag,SEED,args.draws,args.block,path,args.resample_label)
