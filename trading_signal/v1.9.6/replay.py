"""Post-selection only. Pair stored fits, reconstruct cutoffs and audit every execution."""
from baseline import *
from resample import COLS,training,key,StandardScaler
from inputs import MARKETS

def setup():
    dd,x,idx,g,fit,e,*_=old.prepare(bt.prepare_data(),'history',WORK)
    start=g.loc[g.part=='match','day'].min()
    u=g[g.usable&g.entry&g[old.v.prev.X].notna().all(axis=1)&g.part.ne('train')]
    mask=(u.day.values-start,u.i.values)
    end=idx[-1]+1
    assert np.all(np.diff(idx)==1)
    split=idx[0]-start
    f=pd.read_csv(RUN/'history_aligned.csv')
    cases=['2022-01-26','2022-01-28','2022-04-29']
    ev=pd.concat([f[f.date.isin(cases)&f.market.eq('NQ')],f[f.A]],ignore_index=True)
    assert len(ev)==64 and ev.date.tolist()[:3]==cases
    j=ev.day.values-idx[0];i=ev.market.map(dict(zip(MARKETS,range(3)))).values
    tx,y,valid,*_,n=training('history')
    raw=u[COLS].values
    ref=np.load(RUN/'reference.npz')
    names=['Chosen','Amount4']
    e.flags['Chosen']=np.zeros_like(e.flags['Amount4'])
    def replay(rows,block,num):
        rng=np.random.default_rng([20261202,2,block,num])
        days=(rng.integers(n,size=((n+block-1)//block,1))+np.arange(block)).ravel()[:n]%n if num else np.arange(n)
        ii=(days[:,None]*3+np.arange(3)).ravel()
        ii=ii[valid[ii]]
        Z=StandardScaler().fit(tx[ii]).transform(raw)
        assert rows.status.eq('ok').all() and rows.alpha.tolist()==[.01,.1]
        np.testing.assert_allclose(rows['mean'],y[ii].mean())
        scores=np.full((end-start,6),np.nan)
        for k,name in enumerate(names):
            scores[:,3*k:3*k+3][mask]=np.exp(Z@rows[COLS].values[k]+rows.intercept.iloc[k])*rows['mean'].iloc[k]
        assert not np.isinf(scores).any()
        cuts=pd.DataFrame(scores).shift().rolling(252,min_periods=15).quantile(.8).values[split:]
        cuts=np.where(np.isnan(cuts),np.nanquantile(scores[:split],.8,axis=0),cuts)
        scores=scores[split:]
        for k,name in enumerate(names):
            a=slice(3*k,3*k+3)
            e.flags[name][idx]=scores[:,a]>=cuts[:,a]
            if not num:np.testing.assert_array_equal(e.flags[name][idx],ref[name][idx])
        np.testing.assert_allclose(scores[j[:3]][:,[0,3]].T,rows[['jan26','jan28','apr29']],rtol=1e-8)
        book,orders,_=e.run(idx,names,detail=True)
        out=ev[['date','market','A']].copy()
        out['draw']=num
        out['block']=block
        out['selected']=rows.selected.iloc[0]
        for k,name in enumerate(names):
            h=book[book.strategy==name]
            o=orders[orders.strategy==name].set_index(['day','market']).reindex(pd.MultiIndex.from_frame(ev[['day','market']]))
            assert o.held.notna().all()
            if not num:
                r=read('history','ledger').query('strategy==@name')
                np.testing.assert_allclose(r.net_pnl,h.net_pnl,atol=1e-6,rtol=0)
                np.testing.assert_array_equal(r[sb.POSITION],h[sb.POSITION])
            suffix=['_01','_10'][k]
            out['score'+suffix]=scores[j,i+3*k]
            out['cut'+suffix]=cuts[j,i+3*k]
            out['flag'+suffix]=e.flags[name][idx[j],i]
            for col in ['target','held','next_fill','cost']:
                out[col+suffix]=o[col].values
            out['after'+suffix]=h[sb.POSITION].values[j+1,i]
            np.testing.assert_array_equal(out['after'+suffix],o.held.values+o.next_fill.values)
        for col in ['flag','target','next_fill','held','after']:
            out[col+'_diff']=out[col+'_01']!=out[col+'_10']
        out['both']=out.flag_01&out.flag_10
        out['same_direction']=out.flag_diff&(out.flag_01==ev.flag_selected)
        out['joint']=out.same_direction&out.next_fill_diff&out.after_diff
        if not num:
            for a,b in [('flag_diff','A'),('target_diff','B'),('next_fill_diff','fill_change')]:
                np.testing.assert_array_equal(out[a],ev[b])
        return out
    return replay

def run(n,until):
    with stage('固定分歧及極端日配對成交核對','彙整執行穩定度及壓力測試') as c,threadpool_limits(limits=1):
        replay=setup()
        zero=pd.read_csv(OUT/'history_zero.csv')
        replay(zero.iloc[:2],20,0).to_csv(OUT/'event_zero.csv',index=False)
        start=time.monotonic()
        for begin in range(1,n+1,25):
            if until and now()>=until:break
            for block in [20,40]:
                name=f'events_{block}_{begin:05}'
                if c.has(name):continue
                label=key('history',block,begin)
                assert c.has(label)
                df=pd.read_csv(RUN/'batches'/(label+'.csv'),float_precision='round_trip')
                batch=pd.concat([replay(r.iloc[:2],block,num) for num,r in df.groupby('draw')],ignore_index=True)
                assert len(batch)==1600 and not batch.duplicated(['draw','date','market']).any()
                dest=RUN/'batches'/(name+'.csv.gz')
                tmp=dest.with_suffix('.pending')
                batch.to_csv(tmp,index=False,compression={'method':'gzip','compresslevel':3,'mtime':1})
                os.replace(tmp,dest)
                c.commit(name,[dest],f'{name} 已完成，接續下一批')
            if begin==1 or (begin+24)%250==0:print('paired per block',begin+24,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    n=int(sys.argv[1])
    assert 0<n<=10000 and n%25==0
    run(n,sys.argv[2] if len(sys.argv)>2 else None)
