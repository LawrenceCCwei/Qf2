"""Independent, raw-price reconstruction of both directions of every archived substitution."""
from manual import limit, es
from baseline import *
from inputs import MARKETS
def run():
    with threadpool_limits(limits=1):
        data=bt.prepare_data()
        bt.MULT=bt.MULT/10
        dd=dict(data,dollar_changes=data['dollar_changes']/10,cov=data['cov']/100,floor=data['floor']/10)
        ref=np.load(RUN/'reference.npz')
        idx=ref['idx']
        tape,_=old.v.micro(dd,idx)
        a=pd.read_csv(OUT/'interventions.csv')
        b=read('history','ledger')
        details=pd.read_csv(OUT/'path_changes.csv')
        o=read('history','orders')
        rows=[]
        for number,r in enumerate(a.itertuples()):
            record=json.loads((RUN/'batches'/(r.id+'.json')).read_text())
            h=b[b.strategy==r.base].reset_index(drop=True)
            orig=o[o.strategy==r.base].pivot(index='day',columns='market',values='target')[list(MARKETS)].values
            flags=ref[r.base].copy()
            for t,m in record['events']:
                i=MARKETS.index(m)
                flags[t,i]=not flags[t,i]
            held=np.zeros(3,int)
            path=[held];net=[0.];paid=[0.];targets=[]
            raw=ref['target']
            for j,t in enumerate(idx[:-1]):
                q=raw[t].astype(int)
                eligible=tape['eligible'][t]
                notion=np.maximum(abs(tape['mark'][t])*bt.MULT,tape['floor'][t])
                if np.isfinite(notion).all():
                    for i in [0,1]:
                        s=np.sign(q[i])
                        aligned=max(0,held[i]*s)
                        if not (flags[t,i] and eligible[i] and abs(q[i])>aligned):continue
                        history=tape['dollar_changes'][t-251:t+1]
                        history=history[np.isfinite(history).all(1)]
                        if len(history)<180:continue
                        start=held.copy();start[i]=aligned*s
                        pnl=history@start
                        if es(pnl+s*history[:,i])>es(pnl):q[i]=aligned*s
                    q=np.sign(q)*np.minimum(abs(q),np.floor(750000/notion)).astype(int)
                    if abs(q)@notion>1500000:q=(q*(1500000/(abs(q)@notion))).astype(int)
                    goal,_=limit(np.where(eligible,q,held),eligible,tape['cov'][t])
                else:goal=held
                targets.append(goal)
                new=np.where(tape['eligible'][t+1],goal,held)
                if j==len(idx)-2:new[:]=0
                quote=np.maximum(abs(tape['close'][t+1])*bt.MULT,tape['floor'][t])
                fee=np.where(new!=held,abs(new-held)*quote*.0005,0).sum()
                paid.append(fee)
                net.append(held@((tape['mark'][t+1]-tape['mark'][t])*bt.MULT)-fee)
                held=new
                path.append(held)
            delta=np.stack(path)-h[sb.POSITION].values
            flow=np.diff(delta,axis=0,prepend=np.zeros((1,3),int))
            active=np.flatnonzero(delta.any(1)|flow.any(1))
            p=details[details.id==r.id]
            assert h.date.values[active].tolist()==p.date.tolist()
            for col,arr in [('position_change',delta),('fill_change',flow)]:
                assert p[col].tolist()==[','.join(map(str,v)) for v in arr[active]]
            pnl=np.array(net)-h.net_pnl.values
            fees=np.array(paid)-h.trading_cost.values
            np.testing.assert_allclose(pnl[active],p.net_usd,atol=1e-6)
            np.testing.assert_allclose(fees[active],p.fee_usd,atol=1e-6)
            np.testing.assert_allclose([pnl.sum(),fees.sum(),es(np.array(net))-es(h.net_pnl.values)],
                np.array([r.net_pp,r.cost_pp,r.es_pp])*10000,atol=1e-6,rtol=0)
            targetdelta=np.stack(targets)-orig
            tdiff=np.flatnonzero(targetdelta.any(1))
            if len(tdiff):assert idx[tdiff[0]]>=record['events'][0][0]
            rows.append(dict(id=r.id,kind=r.kind,base=r.base,decision=r.date,market=r.market,
                first_target=h.date.iloc[tdiff[0]] if len(tdiff) else '',
                target_market_days=np.count_nonzero(targetdelta),first_fill=r.first,days=r.days,
                last_effect=h.date.iloc[active[-1]] if len(active) else '',net_pp=pnl.sum()/10000))
            if (number+1)%10==0:print(now(),number+1,flush=True)
        pd.DataFrame(rows).to_csv(OUT/'intervention_reconciliation.csv',index=False)
if __name__=='__main__':run()
