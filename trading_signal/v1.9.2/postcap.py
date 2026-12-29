"""Exploratory decision audit. Estimate ES on executable target vectors at t.
The observed fill at t+1 is never used to construct these alternatives.
"""
import numpy as np
import pandas as pd
from inputs import sb,bt,MARKETS,SEED


def paired_delta(before,after,block,rng,draws=10000):
    """Circular blocks on identical dates for both portfolios, fractional 5% tail."""
    n=len(before)
    assert n==len(after) and n>=180
    k,r=divmod(n,20)
    def tail(x):
        y=np.partition(-x,k,axis=1)
        return -(y[:,:k].sum(1)+y[:,k]*r/20)/(n/20)
    values=[]
    for j in range(0,draws,250):
        starts=rng.integers(n,size=(min(250,draws-j),(n+block-1)//block,1))
        sample=(starts+np.arange(block)).reshape(len(starts),-1)[:,:n]%n
        values.append(tail(after[sample])-tail(before[sample]))
    return np.concatenate(values)


def impose(d,t,h,x):
    ok=d['eligible'][t]
    z=h.copy()
    z[ok]=bt.admit(x,bt.order_notional(d,t))[ok]
    return sb.prior.cap_filter(.10)('trial',t,z,ok,d['cov'][t])


def stability(d,idx,engine,tables):
    """P decision, comparing the same h with and without this ONE permission."""
    a=tables['scenario_audit']
    orders=tables['orders']
    p=orders[orders.strategy=='P'].set_index(['day','market'])
    rows=[]
    sc=engine.sc
    for event in a[a.rescued].itertuples():
        t=event.day
        i=MARKETS.index(event.market)
        z=p.loc[t].reindex(MARKETS)
        h=z.held.to_numpy(dtype=int)
        s=int(event.side)
        yes=z.proposed.to_numpy(dtype=int)
        no=yes.copy()
        no[i]=s*max(0,s*h[i])
        target=impose(d,t,h,yes)
        np.testing.assert_array_equal(target,z.target)
        blocked=impose(d,t,h,no)
        start=h.copy()
        if start[i]*s<0: start[i]=0
        end=start.copy()
        end[i]+=s
        for kind,before,after in [('first',start,end),('after_limits',blocked,target)]:
            delta=sc.risk(t,after)-sc.risk(t,before)
            if kind=='first': assert np.isclose(delta,event.delta)
            x=sc.window(t)
            for block in [5,20]:
                rng=np.random.default_rng([SEED,t,i,block])
                v=paired_delta(-x@before,-x@after,block,rng) if np.any(before!=after) else np.zeros(10000)
                rows.append(dict(date=event.date,market=event.market,kind=kind,block=block,
                    before=','.join(map(str,before)),after=','.join(map(str,after)),
                    delta_usd=delta,prob_negative=np.mean(v<0),q025=np.quantile(v,.025),
                    median=np.median(v),q975=np.quantile(v,.975),n=len(x),draws=len(v)))
    return pd.DataFrame(rows)


def joint(d,idx,engine,tables):
    """J keeps P's permission only if the joint group increases AND lowers ES.
    Jv applies the same additional condition to V. No subset search.
    """
    events=[]
    trace=[]
    def decide(key,source,t,h):
        x=engine.target[t]
        s=np.sign(x).astype(int)
        k=np.abs(x).astype(int)
        held=np.maximum(0,s*h)
        active=engine.flags[source][t]&d['eligible'][t]&(k>held)
        allow=np.zeros(3,bool)
        for i in np.flatnonzero(active):
            de=engine.sc.assess(t,h,i,s[i],k[i])['delta']
            if not np.isfinite(de): active[i]=False
            else: allow[i]=de<=0
        no=sb.gated_position(s,k,h,~active)
        if not allow.any(): return no
        yes=sb.gated_position(s,k,h,~active|allow)
        a,b=impose(d,t,h,no),impose(d,t,h,yes)
        real=((s*b>held)&allow).any()
        diff=engine.sc.risk(t,b)-engine.sc.risk(t,a)
        choose=bool(real and diff<0)
        events.append(dict(strategy=key,day=t,date=d['calendar'][t].date(),delta_usd=diff,
            candidates=','.join(np.array(MARKETS)[allow]),changes_own=real,kept=choose,
            expected=','.join(map(str,b if choose else a))))
        return yes if choose else no
    def record(key,t,p,a,g):
        for i,m in enumerate(MARKETS):
            trace.append(dict(strategy=key,day=t,market=m,proposed=p[i],admitted=a[i],target=g[i]))
    b=sb.simulate(d,idx,{k:lambda t,h,k=k,v=v:decide(k,v,t,h) for k,v in [('J','P'),('Jv','V')]},
                  final=True,trace=record)
    orders=engine.verify(b,idx,pd.DataFrame(trace))
    for row in events:
        z=orders[(orders.strategy==row['strategy'])&(orders.day==row['day'])].set_index('market').reindex(MARKETS)
        np.testing.assert_array_equal(z.target,np.fromstring(row['expected'],dtype=int,sep=','))
    return dict(joint_summary=sb.summary(b).reset_index(),joint_events=pd.DataFrame(events),
                joint_ledger=b,scenario_stability=stability(d,idx,engine,tables))
