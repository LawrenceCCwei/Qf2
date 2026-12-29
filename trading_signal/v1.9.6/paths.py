"""Reprice each intervention through the last close, without feeding it into scores."""
from baseline import *
from inputs import MARKETS

def es(x):return sb.empirical_es95_pct(x/bt.CAPITAL)
def vec(x):return ','.join(map(str,map(int,x)))
def tasks(f,idx,ref):
    keys=f.loc[f.A,['day','market']].values.tolist()
    for day,m in keys:yield 'single',str(day)+'_'+m,[(day,m)]
    diff=(ref['Amount4'][sb.POSITION].values!=ref['Chosen'][sb.POSITION].values).any(axis=1)
    grouped=[]
    for start in np.flatnonzero(diff&~np.r_[False,diff[:-1]]):
        end=start
        while diff[end]:end+=1
        # Include signal leading into divergence, through the decision leading to rejoin.
        here=[(day,m) for day,m in keys if idx[start-1]<=day<=idx[end-1]]
        assert here
        grouped.extend(here)
        yield 'episode',str(idx[start-1])+'_'+str(idx[end-1]),here
    # Unfilled orders can diverge without ever creating a holding episode.
    missed=f.loc[f.A&f.B&~f.set_index(['day','market']).index.isin(grouped)]
    assert not missed.base_next_eligible.eq(True).any() and not missed.fill_change.any()
    missed.to_csv(OUT/'unfilled_alerts.csv',index=False)

def run():
    with stage('雙向警報及整段反事實重播','金額模型選參穩定性') as c,threadpool_limits(limits=1):
        f=pd.read_csv(RUN/'history_aligned.csv')
        pack=np.load(RUN/'reference.npz')
        idx=pack['idx']
        d=bt.prepare_data()
        bt.MULT=bt.MULT/10
        dd=dict(d,dollar_changes=d['dollar_changes']/10,cov=d['cov']/100,floor=d['floor']/10)
        real,_=old.v.micro(dd,idx)
        eng=old.engine(real,pack['target'],pd.DataFrame(dict(day=f.day,i=f.market.map(dict(zip(MARKETS,range(3)))),
            usable=f.has_score,vol=f.original,vol252=f.cut_original,vol63=f.cut_original,vol126=f.cut_original,
            ml=f.original,ml_fixed=f.cut_original,ml252=f.cut_original,ml63=f.cut_original,ml126=f.cut_original)))
        b=read('history','ledger')
        ref={k:b[b.strategy==k].reset_index(drop=True) for k in ['Amount4','Chosen']}
        flags={k:pack[k] for k in ref}
        for k in ref:
            eng.flags[k]=flags[k].copy()
            test=eng.run(idx,[k])
            np.testing.assert_array_equal(test[sb.POSITION],ref[k][sb.POSITION])
            np.testing.assert_allclose(test.net_pnl,ref[k].net_pnl,atol=1e-6)
        outputs=[];paths=[]
        for typ,key,events in tasks(f,idx,ref):
            for base,source in [('Chosen','Amount4'),('Amount4','Chosen')]:
                name=f'{typ}_{key}_{base}'
                dest=RUN/'batches'/(name+'.json')
                if not c.has(name):
                    h=ref[base]
                    original=flags[base].copy()
                    eng.flags[base]=original
                    for t,m in events:
                        i=MARKETS.index(m)
                        assert original[t,i]!=flags[source][t,i]
                        original[t,i]=flags[source][t,i]
                    trial=eng.run(idx,[base]).reset_index(drop=True)
                    assert len(trial)==len(idx) and trial.date.tolist()==h.date.tolist()
                    j=min(t for t,m in events)-idx[0]+1
                    delta=trial[sb.POSITION].values-h[sb.POSITION].values
                    assert not delta[:j].any() and not delta[-1].any()
                    changed=delta.any(1)
                    fills=np.diff(delta,axis=0,prepend=np.zeros((1,3)))
                    pnl=trial.net_pnl.values-h.net_pnl.values
                    cost=trial.trading_cost.values-h.trading_cost.values
                    gross=trial.gross_pnl.values-h.gross_pnl.values
                    np.testing.assert_allclose(pnl,gross-cost,atol=1e-6)
                    assert np.max(abs(pnl[:j]))<1e-6
                    active=np.flatnonzero(changed)
                    summary=dict(id=name,kind=typ,base=base,source=source,decisions=len(events),
                        date=h.date.iloc[j-1],market=events[0][1],days=int(changed.sum()),
                        affected_fills=int(np.count_nonzero(fills)),other=bool(np.delete(delta,MARKETS.index(events[0][1]),axis=1).any()) if typ=='single' else None,
                        net_pp=float(pnl.sum()/10000),cost_pp=float(cost.sum()/10000),gross_pp=float(gross.sum()/10000),
                        es_pp=float(es(trial.net_pnl.values)-es(h.net_pnl.values)),
                        first='',rejoin='',last_rejoin='',status='no_change',rediverged=False)
                    if len(active):
                        first=active[0]
                        rejoin=first+np.flatnonzero(~changed[first:])[0]
                        summary.update(first=h.date.iloc[first],rejoin=h.date.iloc[rejoin],
                            last_rejoin=h.date.iloc[active[-1]+1],status='terminal' if rejoin==len(idx)-1 else 'natural',
                            rediverged=bool(changed[rejoin:].any()))
                    changes=[dict(id=name,date=h.date.iloc[a],position_change=vec(delta[a]),fill_change=vec(fills[a]),
                                  net_usd=float(pnl[a]),fee_usd=float(cost[a])) for a in np.flatnonzero(changed|fills.any(1))]
                    assert abs(sum(x['net_usd'] for x in changes)-pnl.sum())<1e-5
                    save(dest,dict(summary=summary,changes=changes,events=events))
                    c.commit(name,[dest],name)
                result=json.loads(dest.read_text())
                outputs.append(result['summary']);paths.extend(result['changes'])
                if len(outputs)%25==0:print(len(outputs),'completed',flush=True)
        tab=pd.DataFrame(outputs)
        assert (tab.kind=='single').sum()==2*f.A.sum()
        tab.to_csv(OUT/'interventions.csv',index=False)
        pd.DataFrame(paths).to_csv(OUT/'path_changes.csv',index=False)
        print(tab.groupby(['kind','base']).agg(n=('id','size'),effective=('days',lambda a:(a>0).sum()),rediverged=('rediverged','sum')))
if __name__=='__main__':run()
