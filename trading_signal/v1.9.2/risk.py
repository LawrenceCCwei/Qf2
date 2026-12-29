"""Point-in-time scenario risk and position decisions."""
import numpy as np
import pandas as pd
from inputs import bt,sb,CAP,MARKETS


def es_loss(losses):
    n=len(losses)
    if n==0: return np.nan
    k,rem=divmod(n,20)
    x=np.partition(-np.asarray(losses,dtype=float),k)
    return -(x[:k].sum()+x[k]*rem/20)/(n/20)


class Scenarios:
    def __init__(self,d):
        self.dx=d['dollar_changes']
        self.cov=d['cov']
        self.windows={}
        self.cache={}

    def window(self,t):
        if t not in self.windows:
            a=self.dx[max(0,t-251):t+1]
            self.windows[t]=a[np.isfinite(a).all(1)]
        return self.windows[t]

    def risk(self,t,h):
        key=(int(t),*map(int,h))
        if key not in self.cache:
            x=self.window(t)
            self.cache[key]=es_loss(-(x@h)) if len(x)>=180 else np.nan
        return self.cache[key]

    def assess(self,t,h,i,s,k):
        start=np.array(h,dtype=int)
        if s*start[i]<0: start[i]=0
        assert s in (-1,1) and k>s*start[i]
        one=start.copy()
        one[i]+=s
        full=start.copy()
        full[i]=s*k
        e0,e1,ek=(self.risk(t,x) for x in (start,one,full))
        def annual(x):
            return np.sqrt(max(0,float(x@self.cov[t]@x)*252))/CAP*100
        return dict(n=len(self.window(t)),es0=e0,es1=e1,es_k=ek,delta=e1-e0,
                    full_delta=ek-e0,annual_delta_pp=annual(one)-annual(start),
                    extra=k-s*start[i],flat=not start.any(),
                    flipped=(e1<=e0<ek or e1>e0>=ek))


def e_limits(d,idx,target,sc):
    trace=[]
    def record(name,t,proposed,admitted,final):
        trace.append((t,final.copy()))
    b=sb.simulate(d,idx,{'Q':lambda t,h:target[t]},trace=record)
    # No notional quote means the shared engine keeps holdings unchanged.
    observed=dict(trace)
    assert len(observed)==len(trace)
    rows=[]
    for h,t in zip(b[sb.POSITION].to_numpy(),idx):
        if t not in observed:
            assert not np.isfinite(bt.order_notional(d,t)).all()
            continue
        final=observed[t]
        s=np.sign(target[t]).astype(int)
        for i in np.flatnonzero((s*final>np.maximum(0,s*h))&d['eligible'][t]):
            rows.append(dict(day=t,market=MARKETS[i],**sc.assess(t,h,i,s[i],int(abs(target[t,i])))))
    a=pd.DataFrame(rows)
    limits=[]
    for m in MARKETS:
        v=a.loc[(a.market==m)&(a.delta>0),'delta']
        limits.append(dict(market=m,positive=len(v),p80=v.quantile(.8),enabled=len(v)>=30))
    return a,pd.DataFrame(limits)


class Engine:
    def __init__(self,d,target,f,sc,limits):
        self.d=d
        self.target=target
        self.sc=sc
        self.cut=np.where(limits.enabled,limits.p80,np.inf)
        self.flags={}
        for name,score,w in [('F','ml','_fixed'),('P','ml','252'),('R','ml','252'),
                            ('V','vol','252'),('P63','ml','63'),('P126','ml','126'),
                            ('V63','vol','63'),('V126','vol','126')]:
            a=np.zeros_like(target,dtype=bool)
            a[f.day,f.i]=f[score]>=f[score+w]
            self.flags[name]=a
        self.valid=np.zeros_like(target,dtype=bool)
        self.valid[f.day,f.i]=f.usable
        self.mult=1.

    def run(self,idx,names,detail=False,exclude=None,final=True,veto=None):
        audit=[]
        decisions=[]
        target=self.target.copy()
        if exclude is not None: target[:,exclude]=0
        sides=np.sign(target).astype(int)
        caps=np.abs(target).astype(int)
        eligible=self.d['eligible']
        cap=sb.prior.cap_filter(.10)
        def choose(name,t,h):
            if name=='S': return target[t]*self.mult
            if name=='Q': return target[t]
            s,k=sides[t],caps[t]
            if name=='M': return sb.gated_position(s,k,h,s*self.d['features'][t,:,4]>0)
            blocked=np.zeros(3,dtype=bool)
            if detail:
                tradable=eligible[t]
                shadow=h.copy()
                shadow[tradable]=bt.admit(target[t],bt.order_notional(self.d,t))[tradable]
                shadow=cap(name,t,shadow,tradable,self.d['cov'][t])
            for i in np.flatnonzero((k>np.maximum(0,s*h))&eligible[t]):
                info=self.sc.assess(t,h,i,s[i],k[i])
                valid=np.isfinite(info['delta'])
                if name=='E':
                    flag=valid and info['delta']>self.cut[i]
                    reason='short_train' if not np.isfinite(self.cut[i]) else ''
                else:
                    flag=self.flags[name][t,i]
                    reason='no_score' if not self.valid[t,i] else ''
                    if name in ('F','R'): valid=True
                if not valid: reason='short_history'
                blocked[i]=valid and flag and (name in ('F','R','E') or info['delta']>0)
                if veto==(name,t,i):
                    blocked[i]=True
                if detail:
                    audit.append(dict(day=t,strategy=name,market=MARKETS[i],current=h[i],
                                      alert=flag,blocked=blocked[i],fallback=reason,
                                      shadow_increase=s[i]*shadow[i]>max(0,s[i]*h[i]),**info))
            return sb.gated_position(s,k,h,~blocked)
        def trace(name,t,p,a,g):
            for i,m in enumerate(MARKETS):
                decisions.append(dict(strategy=name,day=t,market=m,proposed=p[i],admitted=a[i],target=g[i]))
        policies={name:(lambda t,h,name=name:choose(name,t,h)) for name in names}
        book=sb.simulate(self.d,idx,policies,final=final,trace=trace if detail else None)
        if not detail: return book
        orders=self.verify(book,idx,pd.DataFrame(decisions))
        keys=['strategy','day','market']
        a=pd.DataFrame(audit).merge(orders,on=keys,validate='1:1')
        assert len(a)==len(audit) and (a.current==a.held).all()
        a['rescued']=(a.strategy=='P')&a.alert&(a.delta<=0)&~a.liquidation
        a['released']=a.rescued&a.increase
        a['filled_rescue']=a.rescued&a.filled_increase
        return book,orders,a

    def verify(self,book,idx,decisions):
        frames=[]
        for name,b in book.groupby('strategy'):
            assert list(b.date)==list(self.d['calendar'][idx].strftime('%Y-%m-%d'))
            pos=b[sb.POSITION].to_numpy()
            assert (pos[0]==0).all() and (pos[-1]==0).all() and (pos==np.trunc(pos)).all()
            fills=np.diff(pos,axis=0)
            paid=bt.COST_RATE*abs(fills)*np.maximum(abs(self.d['close'][idx[1:]])*bt.MULT,self.d['floor'][idx[:-1]])
            paid=np.where(fills==0,0,paid)
            np.testing.assert_allclose(paid,b[['cost_'+m for m in MARKETS]].values[1:],rtol=0,atol=1e-7)
            gross=pos[:-1]*np.diff(self.d['mark'][idx],axis=0)*bt.MULT
            np.testing.assert_allclose((gross-paid).sum(1),b.net_pnl.values[1:],rtol=0,atol=1e-6)
            for i,m in enumerate(MARKETS):
                frames.append(pd.DataFrame(dict(strategy=name,market=m,day=idx[:-1],held=pos[:-1,i],
                    next_fill=fills[:,i],eligible=self.d['eligible'][idx[:-1],i],
                    next_eligible=self.d['eligible'][idx[1:],i],liquidation=idx[1:]==idx[-1],
                    side=np.sign(self.target[idx[:-1],i]),K=np.abs(self.target[idx[:-1],i]).astype(int),
                    date=b.date.values[:-1],fill_date=b.date.values[1:],cost=paid[:,i])))
        out=pd.concat(frames).merge(decisions,on=['strategy','market','day'],validate='1:1',how='left')
        missing=out.target.isna()
        for t in out.loc[missing,'day'].unique():
            assert not np.isfinite(bt.order_notional(self.d,t)).all()
        out['no_notional']=missing
        out.loc[missing,'target']=out.loc[missing,'held']
        out['order']=out.target-out.held
        expected=np.where(out.liquidation,-out.held,np.where(out.next_eligible,out.order,0))
        np.testing.assert_array_equal(expected,out.next_fill)
        h=np.maximum(0,out.held*out.side)
        out['increase']=(out.target*out.side>h)&~out.liquidation
        out['filled_increase']=((out.held+out.next_fill)*out.side>h)&~out.liquidation
        assert (out.loc[~missing,'proposed'].abs()<=out.loc[~missing,'K']+1).all()
        return out
