"""Rebuild positions without calling the strategy engine. Prices, scores and covariance are fixed inputs."""
from core import *
from fractions import Fraction

def es(dx,pos):
    loss=np.sort(-(dx@pos))[::-1]
    weight=np.minimum(1,np.maximum(0,len(dx)/20-np.arange(len(dx))))
    return loss@weight/weight.sum()
def risk(h,c):
    return np.sqrt(max(0,h@c@h*252))/10000
def capped(d,t,h,x):
    eligible=d['eligible'][t]
    unit=np.maximum(abs(d['mark'][t])*bt.MULT,d['floor'][t])
    if not np.isfinite(unit).all():return h.copy()
    q=np.sign(x)*np.minimum(abs(x),np.floor(750000/unit))
    if abs(q)@unit>1500000:q=q*(1500000/(abs(q)@unit))
    q=np.where(eligible,q,h).astype(int)
    if risk(q,d['cov'][t])<=10:return q
    fs={Fraction(0),Fraction(1)}
    for k in abs(q[eligible]):fs.update(Fraction(j,int(k)) for j in range(1,int(k)))
    best=np.inf
    for f in sorted(fs,reverse=True):
        z=np.array([int(f*int(a)) if ok else a for a,ok in zip(q,eligible)])
        v=risk(z,d['cov'][t])
        if v<best:best=v;ans=z
        if v<=10:break
    return ans
def alerts(tag,c):
    flags={}
    for name in ['B1','V']:
        f=pd.read_csv(V97/f'results_r2/{tag}_scores_{name}.csv')
        for i in (0,1):
            g=f[f.market==M[i]].set_index('day').score
            fallback=g.loc[c['ids']['match']].dropna()
            for t in c['ids']['test']:
                p=g[t]
                if not np.isfinite(p):continue
                x=g.loc[t-252:t-1].dropna()
                if len(x)<(15 if name=='B1' else 126):x=fallback
                for q in ([80,85] if name=='B1' else [80]):
                    flags[name,q,t,i]=p>=np.quantile(x,q/100)
    return flags

class Reconstruction:
    def __init__(self,tag):
        self.c=c=load(tag)
        self.ids=c['ids']['test']
        self.d=c['real']
        self.flags=alerts(tag,c)
        self.x=c['x'].copy()
        self.x[:,2]=0
        self.history={}
        self.es_cache={}
    def veto(self,name,t,h,x):
        blocked=np.zeros(3,bool)
        for i in [0,1]:
            s=int(np.sign(x[i]))
            room=int(abs(x[i]))-max(0,h[i]*s)
            if not self.d['eligible'][t,i] or room<=0:continue
            q=85 if name=='P85' and room==1 else 80
            if not self.flags.get(('B1' if name=='P85' else name,q,t,i),False):continue
            if t not in self.history:
                dx=self.d['dollar_changes'][t-251:t+1]
                self.history[t]=dx[np.isfinite(dx).all(axis=1)]
            dx=self.history[t]
            if len(dx)<180:continue
            key=(t,i,s,*h)
            if key not in self.es_cache:
                a=h.copy()
                if a[i]*s<0:a[i]=0
                b=a.copy();b[i]+=s
                self.es_cache[key]=es(dx,b)>es(dx,a)
            blocked[i]=self.es_cache[key]
        return blocked
    def book(self,name,k,target=None):
        d=self.d;ix=self.ids
        pos=np.zeros((len(ix),3),int)
        prior=np.zeros(len(ix))
        details=[]
        for j,t in enumerate(ix[:-1]):
            h=pos[j]
            x=self.x[t]*(k/.775)
            trad=d['eligible'][t]
            unit=np.maximum(abs(d['mark'][t])*bt.MULT,d['floor'][t])
            if not np.isfinite(unit).all():
                goal=h.copy()
            else:
                first=self.veto(name,t,h,x)
                ref=x.copy()
                ref[first]=np.where(x*h>0,h,0)[first]
                if target is None:proposed=ref.astype(int)
                else:
                    ref[~trad]=h[~trad]
                    initial=risk(ref,d['cov'][t])
                    ratio=min(target/initial,1/.775) if initial else 1.
                    proposed=(ref*ratio).astype(int)
                    proposed[~trad]=h[~trad]
                    second=self.veto(name,t,h,proposed)
                    for i in np.flatnonzero(first|second):
                        if h[i]*x[i]<=0:proposed[i]=0
                        elif abs(proposed[i])>abs(h[i]):proposed[i]=h[i]
                    details.append([t,initial,ratio,*proposed[:2]])
                goal=capped(d,t,h,proposed)
            pos[j+1]=np.where(d['eligible'][t+1],goal,h) if j<len(ix)-2 else 0
            prior[j+1]=risk(pos[j+1],d['cov'][t])
        costs=np.maximum(abs(d['close'][ix[1:]])*bt.MULT,d['floor'][ix[:-1]])*.0005
        qty=abs(np.diff(pos,axis=0))
        fees=np.r_[0,np.where(qty!=0,costs*qty,0).sum(1)]
        gross=np.r_[0,(pos[:-1]*bt.MULT*np.diff(d['mark'][ix],axis=0)).sum(1)]
        return pos,prior,fees,gross,details
def audit_base():
    records=[]
    for tag in TAGS:
        s=Reconstruction(tag)
        b=read(tag+'_ledger')
        grid=read(tag+'_grid')
        trace=read(tag+'_trace')
        for (mode,name),h in b.groupby(['mode','strategy']):
            k=grid.loc[grid.selected&(grid.strategy==name),'k'].item() if mode=='matched' else .775
            target=h.target.iloc[0] if mode=='dynamic' else None
            pos,prior,fees,gross,details=s.book(name,k,target)
            np.testing.assert_array_equal(h[POS],pos)
            err=max(abs(h.net_pnl.values-(gross-fees)))
            assert err<1e-6
            np.testing.assert_allclose(h.trading_cost,fees,rtol=0,atol=1e-6)
            np.testing.assert_allclose(h.prior_cov_risk*100,prior,rtol=0,atol=1e-8)
            if target is not None:
                expected=trace[trace.strategy==name][['day','pre_risk','factor','proposed_NQ','proposed_GC']]
                np.testing.assert_allclose(expected,details,atol=1e-8,rtol=0)
            records.append(dict(period=tag,mode=mode,strategy=name,n=len(h),signals=len(details),position_errors=0,max_usd=err))
        print(tag,'independent positions OK',flush=True)
    write('independent',records)
    log(f'Independent verification {len(records)} books, {sum(x["n"] for x in records)} dates, maximum error {max(x["max_usd"] for x in records):.3g} USD.')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        check();audit_base()
