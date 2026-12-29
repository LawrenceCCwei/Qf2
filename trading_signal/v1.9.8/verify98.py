"""Audit every threshold and check Monte Carlo sensitivity for the preselected P85 only."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
out=root/'results'
def read(name):return pd.read_csv(out/(name+'.csv'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def es(a):
    n=a.shape[-1]/20
    k=int(n)
    x=np.partition(a,k,axis=-1)
    return -(x[...,:k].sum(-1)+x[...,k]*(n-k))/n
def sr(a):return np.sqrt(252)*a.mean(-1)/a.std(-1,ddof=1)
def run():
    for k,h in json.loads((root/'verification.json').read_text()).items():assert sha(out/k)==h,k
    tab=read('thresholds')
    assert tab.shape[0]==16 and not tab.duplicated(['period','q']).any()
    selected=tab[tab.both].q.min()
    assert selected==85
    summary=[];evidence=[];dates=[]
    for period in ['history','main']:
        ledger=read(period+'_ledger')
        common=read(period+'_common')
        orders=read(period+'_orders')
        state=read(period+'_state')
        assert (state['asof']<state.date).all() and ((state.vol>state['median'])==state.state.eq('high')).all()
        assert common.valid.all() and common.room.eq(1).all()
        prior=root.parent/'v1.9.7/results_r2'
        g=pd.read_csv(prior/(period+'_scores_B1.csv'))
        names=pd.read_csv(prior/(period+'_labels.csv'),usecols=['day','date']).drop_duplicates().set_index('day').date
        common['date']=common.day.map(names)
        grid=np.arange(60,100,5)
        for m,a in common.groupby('market'):
            scores=g[g.market==m].set_index('day')
            for row in a.itertuples():
                past=scores.loc[row.day-252:row.day-1,'score'].dropna()
                if len(past)<15:past=scores.loc[scores.part=='match','score'].dropna()
                flags=[getattr(row,'blocked_'+str(q)) for q in grid]
                np.testing.assert_array_equal(flags,scores.loc[row.day,'score']>=np.quantile(past,grid/100))
        b=tab[tab.period==period].set_index('q')
        for q,h in ledger.groupby('q'):
            p=h.net_pnl.values/1e4
            assert h.date.tolist()==state.date.tolist()
            assert np.allclose(p,(h.gross_pnl-h.trading_cost)/1e4,atol=1e-10,rtol=0)
            assert not h.position_CL.any()
            r=orders[orders.q==q]
            inc=0;units=0
            for m in ['NQ','GC']:
                v=h['position_'+m].values
                assert v[0]==v[-1]==0
                f=np.maximum(0,abs(v[1:])-np.maximum(0,np.sign(v[1:])*v[:-1]))
                inc+=(f>0).sum();units+=f.sum()
            assert inc==b.loc[q,'fills'] and units==b.loc[q,'units']
            assert common['blocked_'+str(q)].sum()==b.loc[q,'blocked_same']
            assert (r.filled>0).sum()==inc
            np.testing.assert_allclose([p.sum(),es(p),sr(p)],b.loc[q,['net','es','sr']].values.astype(float),atol=1e-9,rtol=0)
        for q in [80,85]:
            z=orders[orders.q==q].set_index(['day','market'])
            common['actual_'+str(q)]=common.set_index(['day','market']).index.map(z.filled)
        released=common[common.blocked_80&~common.blocked_85].copy()
        dates.append(released[['date','market','held','actual_80','actual_85']].assign(period=period))
        base=ledger[ledger.q==80].reset_index(drop=True)
        alt=ledger[ledger.q==85].reset_index(drop=True)
        np.testing.assert_allclose(base.net_pnl/1e4,state.B1,rtol=0,atol=1e-9)
        for regime in ['normal','high','all']:
            mask=state.state.eq(regime) if regime!='all' else np.ones(len(state),bool)
            x=alt.net_pnl.values[mask]/1e4;y=base.net_pnl.values[mask]/1e4
            summary.append(dict(period=period,state=regime,n=len(x),net=(x-y).sum(),es=es(x)-es(y),sr=sr(x)-sr(y),
                fee=(alt.trading_cost[mask]-base.trading_cost[mask]).sum()/1e4,
                risk=(alt.prior_cov_risk[mask]-base.prior_cov_risk[mask]).mean()*100))
        pnl=np.stack([base.net_pnl,alt.net_pnl])/1e4
        n=pnl.shape[-1]
        for length in [20,40]:
            rng=np.random.default_rng(20261202)
            chunks=[]
            for j in range(500):
                ids=(rng.integers(n,size=(200,(n+length-1)//length,1))+np.arange(length)).reshape(200,-1)[:,:n]%n
                a=pnl[:,ids]
                chunks.append(np.stack([np.diff(v,axis=0)[0] for v in [a.sum(-1),es(a),sr(a)]]))
            all_draws=np.hstack(chunks)
            for k,metric in enumerate(['net','es','sr']):
                for count in [10000,100000]:
                    lo,hi=np.quantile(all_draws[k,:count],[.025,.975])
                    if length==20 and count==10000:
                        ref=read('intervals').query("period==@period and q==85 and metric==@metric")
                        np.testing.assert_allclose([lo,hi],ref[['lo','hi']].values[0],atol=1e-10,rtol=0)
                    evidence.append(dict(period=period,block=length,n=count,metric=metric,lo=lo,hi=hi,
                       within=hi<=.01 if metric=='es' else lo>=(-.5 if metric=='net' else -.02)))
            print(period,length,'verified',flush=True)
    pd.DataFrame(summary).to_csv(out/'p85_state.csv',index=False)
    pd.DataFrame(evidence).to_csv(out/'p85_sensitivity.csv',index=False)
    pd.concat(dates).to_csv(out/'released.csv',index=False)
    files=[*out.glob('*.csv'),root/'PLAN.md',root/'study98.py',root/'verify98.py']
    (root/'audit.json').write_text(json.dumps({p.relative_to(root).as_posix():sha(p) for p in files},indent=2))
if __name__=='__main__':run()
