from pathlib import Path
import os,sys,json,hashlib,datetime,time,traceback
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
V97=ROOT.parent/'v1.9.7'
V98=ROOT.parent/'v1.9.8'
RUN=ROOT/'run'
OUT=ROOT/'results'
for p in (RUN,OUT,RUN/'batches'):p.mkdir(exist_ok=True)
sys.path.insert(0,str(V97))
from engine97 import Sim,load,bt,sb,old,POS,M,TAGS,sha
from stage_d import stats,stress,tail,sharpe
from prices import DATA
NAMES=['Q','V','B1','P85']
MODES=['fixed','matched','dynamic']
PAIRS=['B1-V','B1-Q','P85-B1','P85-V']
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def log(msg):
    with (ROOT/'checkpoint.md').open('a',encoding='utf8') as f:f.write('\n- '+now()+' '+msg+'\n')
    print(now(),msg.encode('ascii','replace').decode(),flush=True)
def write(n,rows):
    p=OUT/(n+'.csv')
    pd.DataFrame(rows).to_csv(p.with_suffix('.pending'),index=False)
    os.replace(p.with_suffix('.pending'),p)
def read(n):return pd.read_csv(OUT/(n+'.csv'))
def check():
    old.check()
    paths=[ROOT/'PLAN.md',ROOT/'core.py',V97/'engine97.py',V97/'stage_d.py',V97/'run_r2/D.json',V98/'audit.json']
    for base,manifest,keys in [(V97,'run_r2/D.json',[f'run_r2/{t}{f}.pkl' for t in TAGS for f in ['','_arrays']]+[f'results_r2/{t}_{f}.csv' for t in TAGS for f in ['ledger','grid','metrics']]),
                               (V98,'audit.json',[f'results/{t}_{f}.csv' for t in TAGS for f in ['state','ledger']])]:
        hashes=json.loads((base/manifest).read_text())
        for k in keys:
            assert sha(base/k)==hashes[k],k
            paths.append(base/k)
    source=json.loads((V97/'run_r2/inputs.json').read_text())
    for k,v in source.items():
        p=ROOT.parents[1]/k
        assert sha(p)==v,k
        paths.append(p)
    inp={p.relative_to(ROOT.parents[1]).as_posix():sha(p) for p in paths}
    path=RUN/'inputs.json'
    if path.exists():assert json.loads(path.read_text())==inp
    else:path.write_text(json.dumps(inp,indent=2))
def context(tag):
    c=load(tag);a=load(tag+'_arrays')
    p85=np.full_like(c['x'],np.nan)
    for i in [0,1]:
        scores=a['B1'][:,i,0]
        for part in ['match','test']:
            match=c['ids']['match']
            for t in c['ids'][part]:
                if not np.isfinite(scores[t]):continue
                past=scores[max(t-252,match[0]):t]
                if np.isfinite(past).sum()<15:
                    if part=='match':continue
                    past=scores[match]
                p85[t,i]=np.nanquantile(past,.85)
    c['cut85']=p85
    return c,a
class Replay(Sim):
    def __init__(self,c,part,a):
        super().__init__(c,part,a)
        self.raw=self.target('B1',.775)
        self.cut85=c['cut85']
        self.eligible=self.d['eligible']
        self.cov=self.d['cov']
    def gate(self,name,t,h,z):
        blocked=np.zeros(3,bool)
        if name=='Q':return blocked
        for i in [0,1]:
            s=int(np.sign(z[i]));r=int(abs(z[i]))-max(0,s*h[i])
            if r<=0 or not self.eligible[t,i]:continue
            v,cut=self.arrays['V' if name=='V' else 'B1'][t,i,:2]
            if name=='P85' and r==1:cut=self.cut85[t,i]
            if not v>=cut:continue
            key=t,*h,i,s
            if key not in self.cache:
                self.cache[key]=self.sc.assess(t,h,i,s,int(abs(z[i])))['delta']
            blocked[i]=self.cache[key]>0
        return blocked
    def adjust(self,name,t,h,goal,trace=None):
        raw=self.raw[t]
        sign=np.sign(raw)
        keep=sign*np.maximum(0,sign*h)
        denied=self.gate(name,t,h,raw)
        can=self.eligible[t]
        w=np.where(can,np.where(denied,keep,raw),h)
        sigma=np.sqrt(max(0,252*(w@self.cov[t]@w)))/1e4
        factor=min(1/.775,goal/sigma) if sigma>0 else 1.
        scaled=np.trunc(w*factor).astype(int)
        scaled[~can]=h[~can]
        again=self.gate(name,t,h,scaled)
        veto=(denied|again)&(abs(scaled)>abs(keep))&can
        scaled[veto]=keep[veto]
        if trace is not None:
            trace.append(dict(strategy=name,day=t,pre_risk=sigma,factor=factor,first=int(denied.sum()),
                    second=int((again&~denied).sum()),clipped=int(veto.sum()),up_cap=factor==1/.775,
                    raw_NQ=raw[0],raw_GC=raw[1],after_gate_NQ=w[0],after_gate_GC=w[1],
                    proposed_NQ=scaled[0],proposed_GC=scaled[1]))
        return scaled
    def book(self,names,mode,values,trace=None):
        def policy(name):
            if mode=='dynamic':
                return lambda t,h:self.adjust(name,t,h,values[name],trace)
            z=self.target(name,values[name])
            def choose(t,h):
                x=z[t];s=np.sign(x)
                return np.where(self.gate(name,t,h,x),s*np.maximum(0,s*h),x)
            return choose
        return sb.simulate(self.d,self.idx,{name:policy(name) for name in names},final=self.test)
def match(tag,s):
    table=pd.read_csv(V97/f'results_r2/{tag}_grid.csv')
    ref=s.book(['B1'],'fixed',{'B1':.775})
    target=ref.prior_cov_risk.mean()*100
    assert np.isfinite(ref.prior_cov_risk).all()
    write(tag+'_calibration_days',ref[['date','prior_cov_risk',*POS]])
    grid=[];ks={}
    for name in NAMES:
        for tick in ([31] if name=='B1' else range(1,41)):
            k=tick/40
            b=s.book([name],'matched',{name:k})
            assert np.isfinite(b.prior_cov_risk).all()
            risk=b.prior_cov_risk.mean()*100
            if name!='P85':
                prev=table[(table.strategy==name)&(table.k==k)].risk.item()
                assert abs(risk-prev)<1e-9,(name,k,risk,prev)
            grid.append(dict(period=tag,strategy=name,k=k,risk=risk,target=target,residual=risk-target))
        ks[name]=min((r for r in grid if r['strategy']==name),key=lambda r:(round(abs(r['residual']),12),r['k']))['k']
        print(tag,name,ks[name],flush=True)
    for r in grid:r['selected']=r['k']==ks[r['strategy']]
    write(tag+'_grid',grid)
    return target,ks
def calc(tag):
    c,a=context(tag)
    target,ks=match(tag,Replay(c,'match',a))
    s=Replay(c,'test',a)
    oldbook=pd.read_csv(V97/f'results_r2/{tag}_ledger.csv')
    scan=pd.read_csv(V98/f'results/{tag}_ledger.csv')
    dates=s.d['calendar'][s.idx].strftime('%Y-%m-%d')
    q=pd.read_csv(DATA/'daily.csv').pivot(index='date',columns='symbol',values='volume').reindex(dates)
    vol=np.floor(np.column_stack([q[['MNQ','MGC']].fillna(0).values,np.zeros(len(q))])*.01).astype(int)
    books=[];metrics=[];trace=[];checks=[]
    for mode,values in [('fixed',dict.fromkeys(NAMES,.775)),('matched',ks),('dynamic',dict.fromkeys(NAMES,target))]:
        book=s.book(NAMES,mode,values,trace)
        for name in NAMES:
            b=book[book.strategy==name].reset_index(drop=True)
            risk=100*b.prior_cov_risk.values
            assert np.isfinite(risk).all() and not b.position_CL.any()
            assert not b[POS].iloc[[0,-1]].values.any()
            if mode!='dynamic' and (name!='P85' or values[name]==.775):
                ref=scan[scan.q==85] if name=='P85' else oldbook[(oldbook.strategy==name)&(oldbook['mode']==mode)]
                assert ref.date.tolist()==b.date.tolist()
                np.testing.assert_array_equal(ref[POS],b[POS])
                err=np.max(abs(ref[['gross_pnl','trading_cost','net_pnl']].values-b[['gross_pnl','trading_cost','net_pnl']].values))
                assert err<=1e-6
                checks.append(dict(period=tag,mode=mode,strategy=name,days=len(b),max_err=err))
            books.append(b.assign(mode=mode,target=target))
            for case in ['5bps','10bps','1pct']:
                data=stress(s,b,vol,case)
                metrics.append(dict(period=tag,mode=mode,strategy=name,case=case,target=target,
                    target_mae=np.mean(abs(risk-target)) if case!='1pct' else np.nan,
                    k=values[name] if mode!='dynamic' else np.nan,**data))
    write(tag+'_ledger',pd.concat(books));write(tag+'_metrics',metrics);write(tag+'_checks',checks)
    write(tag+'_trace',trace)
    log(f'{tag} target {target:.6f}%, {ks}, {len(checks)} baseline books verified, {len(trace)} dynamic decisions.')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        check()
        for t in TAGS:calc(t)
        check()
        log('Core complete. Next: paired inference, target uncertainty, independent audit.')
