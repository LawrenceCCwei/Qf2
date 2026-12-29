"""Independent frozen-ledger stress accounting, including partial executions."""
from baseline import *
from prices import DATA

def tail(x):
    n=x.shape[-1]*.05
    k=int(n)
    s=np.partition(x,k,axis=-1)
    return -(s[...,:k].sum(-1)+(n-k)*s[...,k])/n

def sr(x):return np.sqrt(252)*x.mean(-1)/x.std(-1,ddof=1)
def intervals(tag,a):
    rng=np.random.default_rng(20261202)
    n=a.shape[-1]
    ranges=[]
    for j in range(100):
        starts=rng.integers(n,size=(100,(n+19)//20))
        indexes=(starts[:,:,None]+np.arange(20)).reshape(100,-1)[:,:n]%n
        samples=a[:,indexes]
        ranges.append(np.stack([np.diff(fn(samples),axis=0)[0] for fn in (tail,sr)],axis=1))
    draws=np.vstack(ranges)
    assert draws.shape==(10000,2)
    np.save(RUN/(tag+'_paired.npy'),draws)
    for j,fn in enumerate((tail,sr)):
        lo,hi=np.quantile(draws[:,j],[.025,.975])
        yield dict(period=tag,metric=['es','sr'][j],delta=np.diff(fn(a))[0],lo=lo,hi=hi)

def run():
    with stage('壓力重建與配對區間','獨立核對限額與極端案例') as c,threadpool_limits(limits=1):
        if c.has('stress'):return
        summary=[];details=[];ci=[];residual=[]
        daily=pd.read_csv(DATA/'daily.csv')
        data=bt.prepare_data()
        bt.MULT=bt.MULT/10
        dd=dict(data,dollar_changes=data['dollar_changes']/10,cov=data['cov']/100,floor=data['floor']/10)
        for tag in ['history','main','episodes']:
            short=tag=='episodes'
            symbols=['MNQ','MGC','MCL'] if short else ['MNQ','MGC']
            b=pd.read_csv(SRC/'episodes.csv') if short else read(tag,'ledger').assign(segment=0)
            dates=b[b.strategy=='Amount4'].date
            ids=data['calendar'].get_indexer(pd.to_datetime(dates))
            assert min(ids)>0
            prices=[];volume=[]
            for symbol in symbols:
                if short:
                    q=pd.read_csv(next(DATA.glob(symbol+'_daily*.csv')))
                    q.index=q.datetime.str[:10]
                else:q=daily[daily.symbol==symbol].set_index('date')
                prices.append(q.close.reindex(dates).values)
                volume.append(q.volume.reindex(dates).fillna(0).values)
            px=np.column_stack(prices)*np.array([2,10,100])[:len(symbols)]
            assert np.isfinite(px).all()
            v=np.column_stack(volume)
            tape=dd if short else old.v.micro(dd,ids)[0]
            cov=tape['cov'][ids-1,:len(symbols),:len(symbols)]
            pnl=[]
            for name in ['Amount4','Chosen']:
                h=b[b.strategy==name].reset_index(drop=True)
                assert h.date.tolist()==dates.tolist()
                x=h[sb.POSITION[:len(symbols)]].values
                first=h.segment.ne(h.segment.shift()).values
                last=h.segment.ne(h.segment.shift(-1)).values
                assert not x[first|last].any() and first.sum()==(12 if short else 1)
                for case,cap in [('5bps',None),('10bps',None),('10pct',.1),('1pct',.01)]:
                    pos=np.zeros_like(x);fills=np.zeros_like(x)
                    for t in range(len(x)):
                        oldpos=0 if first[t] else pos[t-1]
                        qty=x[t]-oldpos
                        if cap:
                            lim=np.floor(v[t]*cap)
                            qty=np.clip(qty,-lim,lim)
                        fills[t]=qty
                        pos[t]=oldpos+qty
                    gross=np.roll(pos,1,axis=0)*np.diff(px,axis=0,prepend=px[:1])
                    gross[first]=0
                    cost=abs(fills)*px*(.001 if case=='10bps' else .0005)
                    net=(gross-cost).sum(axis=1)/10000
                    risk=np.sqrt(np.maximum(0,252*np.einsum('ij,ijk,ik->i',pos,cov,pos)))/10000
                    if not cap:
                        np.testing.assert_allclose(gross.sum(1),h.gross_pnl,atol=1e-6)
                        np.testing.assert_allclose(cost.sum(1),h.trading_cost*(2 if case=='10bps' else 1),atol=1e-6)
                        np.testing.assert_allclose(risk,100*h.prior_cov_risk,atol=1e-8)
                    if case=='5bps':
                        np.testing.assert_allclose(net,h.net_pnl/10000,atol=1e-10)
                        pnl.append(net)
                    group=dict(period=tag,strategy=name,scenario=case)
                    summary.append(dict(**group,n=len(x),partial=(pos!=x).sum(),remaining=abs(pos[last]).sum(),
                        flat=(pos==0).all(1).sum(),risk=np.nanmean(risk),cost=cost.sum()/10000,
                        net=net.sum(),es=tail(net),sr=sr(net) if not short else np.nan))
                    for i,symbol in enumerate(symbols):
                        details.append(pd.DataFrame(dict(**group,date=h.date,segment=h.segment,symbol=symbol,
                            target=x[:,i],after=pos[:,i],fill=fills[:,i],unfilled=x[:,i]-pos[:,i],
                            volume=v[:,i],cost=cost[:,i]/10000,gross=gross[:,i]/10000,end=last)))
                        for t in np.flatnonzero(last):
                            residual.append(dict(**group,date=h.date[t],segment=h.segment[t],symbol=symbol,
                                units=pos[t,i],close_notional_pct=pos[t,i]*px[t,i]/10000))
            if not short:ci.extend(intervals(tag,np.array(pnl)))
        a=pd.DataFrame(summary)
        keys=['period','strategy','scenario']
        for t,ref,k in [(a,'summary',keys),(pd.DataFrame(ci),'intervals',['period','metric'])]:
            r=pd.read_csv(SRC/(ref+'.csv')).set_index(k)
            s=t.set_index(k)
            assert s.index.is_unique
            r=r.loc[s.index]
            for col in r:
                ok=r[col].notna()
                np.testing.assert_allclose(s.loc[ok,col],r.loc[ok,col],atol=1e-7,rtol=0)
        diff=a.set_index(keys).xs('Chosen',level=1)-a.set_index(keys).xs('Amount4',level=1)
        assert np.nanmax(abs(diff.loc['main'].values))<1e-10
        paths=[RUN/(t+'_paired.npy') for t in ['main','history']]
        for title,tab in [('stress',a),('stress_delta',diff.reset_index()),('paired',pd.DataFrame(ci)),
                          ('residual',pd.DataFrame(residual)),('executions',pd.concat(details))]:
            dest=OUT/(title+'.csv')
            tab.to_csv(dest,index=False)
            paths.append(dest)
        c.commit('stress',manifest('stress',paths),'重建交易與抽樣區間完成')
        print(diff.loc['history'].round(6))
        print(pd.DataFrame(ci))
if __name__=='__main__':run()
