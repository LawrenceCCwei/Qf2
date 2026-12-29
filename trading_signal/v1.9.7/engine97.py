from pathlib import Path
import json, sys, hashlib, pickle, datetime, traceback
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
RUN=ROOT/'run_r2'
OUT=ROOT/'results_r2'
for p in (RUN,OUT):p.mkdir(exist_ok=True)
OLD=ROOT.parent/'v1.9.5'
sys.path.insert(0,str(OLD))
import run as old
from inputs import bt,sb,MARKETS
from risk import Scenarios
M=list(MARKETS)
POS=sb.POSITION
MULT=bt.MULT.copy()
TAGS=['history','main']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def log(s):
    with (ROOT/'checkpoint.md').open('a',encoding='utf8') as f:f.write('\n- '+datetime.datetime.now().astimezone().isoformat(timespec='seconds')+' '+s+'\n')
    print(s.encode('ascii','replace').decode(),flush=True)
def dump(name,x):
    df=x if isinstance(x,pd.DataFrame) else pd.DataFrame(x)
    df.to_csv(OUT/(name+'.csv'),index=False)
def read(name):return pd.read_csv(OUT/(name+'.csv'))
def save(tag,x): (RUN/(tag+'.pkl')).write_bytes(pickle.dumps(x))
def load(tag):
    bt.MULT=MULT/10
    return pickle.loads((RUN/(tag+'.pkl')).read_bytes())
def digest(stage):
    files=[*ROOT.glob('*.py'),*ROOT.glob('RESEARCH*md'),ROOT/'blocked_universe.csv',*OUT.glob('*.csv'),*RUN.glob('*.pkl')]
    (RUN/(stage+'.json')).write_text(json.dumps({p.relative_to(ROOT).as_posix():sha(p) for p in files},indent=2))
def prepare():
    old.check()
    for f,h in json.loads((OLD/'verification.json').read_text()).items():assert sha(OLD/'results'/f)==h
    src=[ROOT/'blocked_universe.csv',*ROOT.glob('RESEARCH*md'),OLD/'verification.json',old.OLD/'results/audit.json']
    for i in range(1,6):src+=list((ROOT.parent/f'v1.9.{i}').glob('*.py'))
    src+=list(bt.ROOT.glob('*.csv'))+list(bt.ROOT.glob('*.py'))+[bt.ROOT/'manifest.json']
    src+=[ROOT.parent/'v1.9.6/run'/f'{tag}_audit.csv' for tag in TAGS]
    (RUN/'inputs.json').write_text(json.dumps({p.relative_to(ROOT.parents[1]).as_posix():sha(p) for p in src},indent=2))
    d=bt.prepare_data()
    for tag in TAGS:
        bt.MULT=MULT.copy()
        dd,x,idx,g,fit,e,b,o,p,q=old.prepare(d,tag,RUN)
        ids={k:g[g.part==k].day.unique() for k in ['train','match','test']}
        assert np.array_equal(ids['test'],idx)
        sd=np.nanstd(dd['dollar_changes'][ids['train'],:2],axis=0,ddof=1)
        assert np.all(np.isfinite(sd)&(sd>0))
        direction=np.sign(x)*np.r_[100000/(np.sqrt(504)*sd),0]
        save(tag,dict(tag=tag,dd=dd,real=e.d,x=x,ids=ids,g=g,p=p,q=q,D=direction))
        print('prepared',tag,flush=True)
def thresholds(c,model,p):
    g=c['g']
    a=np.full((len(c['x']),3,5),np.nan)
    detail=[]
    for m,h in g.groupby('market'):
        i=M.index(m)
        scores=p.loc[h.index].values
        parts=h.part.values
        match=scores[parts=='match'];match=match[np.isfinite(match)]
        train=scores[parts=='train'];train=train[np.isfinite(train)]
        for j,t in enumerate(h.day.values):
            part=parts[j]
            if part=='train':continue
            past=scores[max(0,j-252):j]
            past=past[(parts[max(0,j-252):j]!='train')&np.isfinite(past)]
            raw=len(past);source='rolling'
            if raw<(126 if model=='V' else 15):
                if part=='test':past=match;source='match'
                elif model=='V':past=train;source='train'
                else:past=np.array([]);source='warmup'
            n=len(past);v=scores[j]
            cut=np.quantile(past,.8) if n else np.nan
            l=int(sum(past<v));eq=int(sum(past==v))
            a[t,i]=v,cut,n,l,eq
            detail.append(dict(period=c['tag'],model=model,part=part,market=m,day=t,score=v,cut=cut,raw=raw,source=source,n=n,lower=l,ties=eq,alert=v>=cut))
    if model in ['B1','V']:
        test=g.part.eq('test')
        target=c['q'] if model=='B1' else g.vol252
        np.testing.assert_allclose(a[g.day[test],g.i[test],1],target[test],rtol=0,atol=1e-8)
    dump(c['tag']+'_scores_'+model,detail)
    return a
def allowed(r,n,l,e):
    return min(r,5*r*(2*n-2*l-e)//(4*n))
class Sim:
    def __init__(self,c,part,arrays):
        self.c=c;self.arrays=arrays;self.test=part=='test'
        self.d=c['real' if self.test else 'dd'];self.idx=c['ids'][part]
        self.sc=Scenarios(self.d)
        self.prices=np.maximum(abs(self.d['close'][self.idx[1:]])*bt.MULT,self.d['floor'][self.idx[:-1]])
        self.dx=np.diff(self.d['mark'][self.idx],axis=0)*bt.MULT
        self.cache={}
    def target(self,name,k,exclude=None):
        z=self.c['D']*k if name=='D' else self.c['x']*(k/.775)
        z[:,2]=0
        if exclude is not None:z[:,exclude]=0
        return z
    def proposal(self,name,t,h,z,records=None,release=()):
        if name in ('Q','D'):return z
        m={'C1':'B1','J1':'B1','C1m':'B1m','C5':'B5'}.get(name,name)
        a=z.astype(int)
        for i in (0,1):
            s=int(np.sign(z[i]));start=max(0,s*h[i]);r=int(abs(z[i]))-start
            if r<=0 or not self.d['eligible'][t,i]:continue
            key=(t,*h,i,s)
            if key not in self.cache:
                self.cache[key]=self.sc.assess(t,h,i,s,start+1)['delta']
            delta=self.cache[key]
            v,cut,n,l,e=self.arrays[m][t,i]
            valid=bool(delta>0 and np.isfinite(v) and n>0)
            block=valid and v>=cut
            b=0 if block else r
            u=allowed(r,int(n),int(l),int(e)) if valid else r
            j=b if 0<u<r else u
            if r==1:assert j==u
            y=u if name.startswith('C') else j if name=='J1' else b
            if i in release:y=r
            a[i]=s*(start+y)
            if records is not None:
                raw=r*min(1,(2*n-2*l-e)*5/(4*n)) if valid and name.startswith('C') else y
                records.append(dict(day=t,i=i,market=M[i],side=s,held=h[i],room=r,delta=delta,has_score=np.isfinite(v),
                  valid=valid,block=block,binary=b,continuous=u,jump=j,raw=raw,used=y))
        return a
    def run(self,name,k=.775,detail=False,exclude=None,release=None):
        z=self.target(name,k,exclude);rec=[];targets=[];proposals=[]
        def act(t,h):return self.proposal(name,t,h,z[t],rec if detail else None,release.get(t,()) if release else ())
        def trace(_,t,p,a,q):
            targets.append((t,q.copy()));proposals.append((t,p.copy()))
        b=sb.simulate(self.d,self.idx,{name:act},final=self.test,trace=trace if detail else None)
        if not detail:return b
        pos=b[POS].values
        goal=pos[:-1].copy();prop=np.full(goal.shape,np.nan)
        for t,q in targets:
            if t<self.idx[-1]:goal[t-self.idx[0]]=q
        for t,p in proposals:
            if t<self.idx[-1]:prop[t-self.idx[0]]=p
        expect=np.where(self.d['eligible'][self.idx[1:]],goal,pos[:-1])
        if self.test:expect[-1]=0
        np.testing.assert_array_equal(expect,pos[1:])
        fees=np.where(pos[1:]==pos[:-1],0,abs(pos[1:]-pos[:-1])*self.prices*.0005)
        np.testing.assert_allclose((pos[:-1]*self.dx-fees).sum(1),b.net_pnl.values[1:],atol=1e-6,rtol=0)
        for r in rec:
            i=r['i'];j=r['day']-self.idx[0];s=r['side'];a=max(0,s*r['held'])
            r.update(post=max(0,s*goal[j,i]-a),filled=max(0,s*pos[j+1,i]-a),fee=fees[j,i],liquidation=j==len(goal)-1)
        return b,goal,prop,pd.DataFrame(rec)
    def calibrate(self,name,goal):
        rows=[]
        for tick in ([31] if name=='B1' else range(1,81 if name=='D' else 41)):
            k=tick/40
            b=self.run(name,k)
            risk=b.prior_cov_risk.values
            assert np.isfinite(risk).all()
            v=risk.mean()*100
            rows.append(dict(period=self.c['tag'],strategy=name,k=k,risk=v,residual=v-goal,missing=0))
        best=min(rows,key=lambda r:(round(abs(r['residual']),12),r['k']))
        for r in rows:r.update(selected=r is best,boundary=r['k'] in (.025,2 if name=='D' else 1))
        return best['k'],rows
if __name__=='__main__':
    with threadpool_limits(limits=1):prepare()
