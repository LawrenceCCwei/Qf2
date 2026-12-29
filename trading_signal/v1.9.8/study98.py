from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'v1.9.7'))
from engine97 import Sim,load,TAGS,POS,M,sha,RUN,OUT,threadpool_limits
from stage_d import stats,tail,sharpe
import numpy as np
import pandas as pd
import json
DEST=ROOT/'results'
DEST.mkdir(exist_ok=True)
GRID=list(range(60,100,5))
def save(name,rows):
    pd.DataFrame(rows).to_csv(DEST/(name+'.csv'),index=False)

class Scan(Sim):
    def proposal(self,name,t,h,z,records=None,release=()):
        rec=[]
        a=super().proposal('B1',t,h,z,rec)
        for r in rec:
            if r['room']==1 and r['valid']:
                i=r['i']
                r['block']=self.arrays['B1'][t,i,0]>=self.cuts[name][t,i]
                r['used']=int(not r['block'])
                a[i]=r['side']*(max(0,h[i]*r['side'])+r['used'])
        records.extend(rec)
        return a
    def compute(self):
        self.cuts={q:np.full_like(self.c['x'],np.nan) for q in GRID}
        for i in [0,1]:
            scores=self.arrays['B1'][:,i,0]
            match=scores[self.c['ids']['match']]
            for t in self.idx:
                past=scores[t-252:t]
                if np.isfinite(past).sum()<15:past=match
                v=np.nanquantile(past,np.array(GRID)/100)
                for q,h in zip(GRID,v):self.cuts[q][t,i]=h
            np.testing.assert_allclose(self.cuts[80][self.idx,i],self.arrays['B1'][self.idx,i,1],rtol=0,atol=1e-8)
def metrics(b):
    return dict(**stats(b.net_pnl.values/1e4),risk=b.prior_cov_risk.mean()*100,cost=b.trading_cost.sum()/1e4)
def regime(tag,c,book,ref):
    g=c['g'];x=g[g.market=='NQ'].set_index('day').vol20
    idx=c['ids']['test']-2
    vol=x.loc[idx].values
    med=x.shift().rolling(252,min_periods=126).median().loc[idx].values
    assert np.isfinite(vol+med).all()
    state=np.where(vol>med,'high','normal')
    records=[]
    frame=pd.DataFrame(dict(period=tag,date=book.date,asof=x.index.to_series().map(g[g.market=='NQ'].set_index('day').date).loc[idx].values,
                            vol=vol,median=med,state=state,B1=book.net_pnl.values/1e4))
    for mode in ['fixed','matched']:
        v=ref[(ref.strategy=='V')&(ref['mode']==mode)].reset_index(drop=True)
        assert v.date.tolist()==book.date.tolist()
        frame['V_'+mode]=v.net_pnl.values/1e4
        for name in ['high','normal','all']:
            ix=state==name if name!='all' else np.ones(len(book),bool)
            a=metrics(book[ix]);b=metrics(v[ix])
            records.append(dict(period=tag,mode=mode,state=name,n=ix.sum(),k=v.k.iloc[0],
              **{'B1_'+m:z for m,z in a.items()},**{'V_'+m:z for m,z in b.items()},
              **{'delta_'+m:a[m]-b[m] for m in a},matched=abs(a['risk']-b['risk'])<=.25))
        assert abs(records[-1]['delta_net']-sum(r['delta_net'] for r in records[-3:-1]))<1e-8
    save(tag+'_state',frame)
    return records
def intervals(tag,pnl):
    n=pnl.shape[1];rng=np.random.default_rng(20261202);out=[]
    for _ in range(100):
        j=(rng.integers(n,size=(100,(n+19)//20,1))+np.arange(20)).reshape(100,-1)[:,:n]%n
        x=pnl[:,j]
        m=np.stack([x.sum(-1),tail(x),sharpe(x)])
        out.append(m-m[:,4:5])
    values=np.concatenate(out,axis=2)
    assert np.isfinite(values).all()
    ci=np.quantile(values,[.025,.975],axis=2)
    return [dict(period=tag,q=q,metric=key,lo=ci[0,k,i],hi=ci[1,k,i]) for i,q in enumerate(GRID) for k,key in enumerate(['net','es','sr'])]
def run():
    hashes=json.loads((RUN/'D.json').read_text())
    results=[];states=[];ci=[]
    for tag in TAGS:
        for key in ['run_r2/'+tag+'.pkl','run_r2/'+tag+'_arrays.pkl','results_r2/'+tag+'_ledger.csv']:
            assert sha(RUN.parent/key)==hashes[key]
        c=load(tag);s=Scan(c,'test',load(tag+'_arrays'));s.compute()
        ref=pd.read_csv(OUT/(tag+'_ledger.csv'))
        base=ref[(ref.strategy=='B1')&(ref['mode']=='fixed')].reset_index(drop=True)
        states.extend(regime(tag,c,base,ref))
        bench=metrics(base)
        rows=[];books=[];recs=[]
        for q in [80]+[k for k in GRID if k!=80]:
            b,goal,prop,r=s.run(q,detail=True)
            if q==80:
                np.testing.assert_array_equal(b[POS],base[POS])
                np.testing.assert_allclose(b.net_pnl,base.net_pnl,atol=1e-6,rtol=0)
                common=r[(r.room==1)&r.valid].copy()
                assert common.block.sum()==(69 if tag=='history' else 84)
                fixed_score=s.arrays['B1'][common.day,common.i,0]
            common['blocked_'+str(q)]=fixed_score>=s.cuts[q][common.day,common.i]
            one=r[r.room==1]
            m=metrics(b)
            rows.append(dict(period=tag,q=q,common_n=len(common),blocked_same=common['blocked_'+str(q)].sum(),
              one_n=len(one),blocked_one=one.block.sum(),blocked_all=r.block.sum(),one_fills=(one.filled>0).sum(),
              fills=(r.filled>0).sum(),units=r.filled.sum(),**m,**{'d_'+k:m[k]-bench[k] for k in m}))
            books.append(b.assign(q=q))
            recs.append(r[['day','market','held','room','valid','block','used','post','filled','fee']].assign(q=q))
        save(tag+'_common',common)
        save(tag+'_orders',pd.concat(recs))
        book=pd.concat(books)
        save(tag+'_ledger',book)
        z=pd.DataFrame(rows).sort_values('q')
        assert z.blocked_same.is_monotonic_decreasing
        baseline=z[z.q==80].iloc[0]
        z['screen']=(z.blocked_same<baseline.blocked_same)&(z.fills>=baseline.fills)&(z.d_es<=.01)&(z.d_sr>=-.02)&(z.d_net>=-.5)&(z.d_risk.abs()<=.25)
        results.append(z)
        print(z[['period','q','blocked_same','fills','net','es','sr','screen']].round(5).to_string(index=False),flush=True)
        ci.extend(intervals(tag,book.pivot(index='date',columns='q',values='net_pnl')[GRID].values.T/1e4))
    tab=pd.concat(results)
    iv=pd.DataFrame(ci)
    iv['within']=np.where(iv.metric=='es',iv.hi<=.01,iv.lo>=iv.metric.map({'net':-.5,'sr':-.02}))
    tab=tab.merge(iv.groupby(['period','q']).within.all().reset_index(),on=['period','q'])
    tab['both']=tab.groupby('q').screen.transform('all')
    save('thresholds',tab);save('intervals',iv);save('regime',states)
    (ROOT/'verification.json').write_text(json.dumps({p.name:sha(p) for p in sorted(DEST.glob('*.csv'))},indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
