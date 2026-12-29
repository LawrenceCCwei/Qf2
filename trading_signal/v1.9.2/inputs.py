"""Read-only adapter around v1.9.1. No calls to its output writer."""
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'v1.9.1'
PROJECT=ROOT.parents[1]
spec=importlib.util.spec_from_file_location('frozen191',PREV/'study.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
bt,sb=old.bt,old.sb
PERIODS={'main':(2019,2024,bt.TEST_END),'history':(2017,2020,pd.Timestamp('2023-12-31'))}
MARKETS=bt.MARKETS
CAP=bt.CAPITAL
MODELS=['constant','vol','base','ml']
SEED=bt.SEED


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hashes():
    dirs=[ROOT.parent/f'v1.{v}' for v in ['8.8','8.9','9.0','9.1']]
    paths=[p for folder in dirs for p in folder.rglob('*') if p.is_file() and p.suffix in ('.py','.csv','.md','.png')]
    paths+=list(bt.ROOT.glob('*.csv'))+[bt.ROOT/'manifest.json', ROOT/'RESEARCH_PLAN.md']
    paths+=[Path(m.__file__) for m in tuple(sys.modules.values()) if getattr(m,'__file__',None)
            and Path(m.__file__).is_relative_to(PROJECT/'project_reports') and m.__file__.endswith('.py')]
    return {p.relative_to(PROJECT).as_posix():digest(p) for p in sorted(set(paths))}


def manifest(out):
    prev=hashes()
    record=dict(inputs=prev,code={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(ROOT.rglob('*.py'))},
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,
        seed=SEED,capital=CAP,rate=bt.COST_RATE,primary='P-V',secondary=['P-S','P-R','R-F'],
        tolerance_pp=.25,dates=PERIODS,blocks=[20,40],draws=10000,threshold=.8,
        windows=[252,126,63],es_window=252,min_complete=180,penalty_C=.1)
    (out/'run_manifest.json').write_text(json.dumps(record,indent=2,default=str),encoding='utf8')
    return prev


def replay(d,tag,cutoff=None):
    old.TABLES.clear()
    a,parts,f=old.prepare(d,tag,*PERIODS[tag])
    # The original fit also asserts a full-sample identity for the unaltered main panel.
    old.fit(f,tag if cutoff is None else 'perturbed')
    side=np.sign(a)
    K=abs(np.trunc(a))
    def gate(mask):
        return lambda t,h:sb.gated_position(side[t],K[t],h,~mask[t])
    rules={'pure':lambda t,h:a[t],'momentum':gate(~(d['features'][:,:,4]*side>0))}
    for name,col in [('expand','tail_expand'),('usd_expand','dollar_event_expand')]:
        limit=f[f.part=='match'].groupby('market')[col].quantile(.8)
        flag=np.zeros_like(a,dtype=bool)
        flag[f.day,f.i]=f[col]>=f.market.map(limit)
        rules[name]=gate(flag)
    ledger=sb.simulate(d,parts['test'],rules,final=True)
    frozen=pd.read_csv(PREV/'results/ledger.csv')
    checks=[]
    for name,b in ledger.groupby('strategy'):
        ref=frozen[(frozen.period==tag)&(frozen.strategy==name)]
        assert b.date.tolist()==ref.date.tolist() and len(b)==len(parts['test'])
        if cutoff is not None:
            stop=d['calendar'][cutoff].date().isoformat()
            b=b[b.date<=stop]
            ref=ref[ref.date<=stop]
        np.testing.assert_array_equal(b[sb.POSITION].values,ref[sb.POSITION].values)
        row=dict(strategy=name,days=len(b),positions_equal=True)
        for key in ['net_pnl','trading_cost','gross_pnl']:
            row[key+'_max_error']=abs(b[key].values-ref[key].values).max()
            assert row[key+'_max_error']<=1e-6
        checks.append(row)
    for group in parts:
        g=f[(f.part==group)&f.dollar_event.notna()]
        assert g.day.max()+2<=parts[group][-1]
    f['vol20']=d['v20'][f.day,f.i]
    f['ml']=f.dollar_event_expand
    f['base']=f.dollar_event_base
    train=f.part.eq('train')&f.dollar_event.notna()
    valid=f.usable
    f['constant']=f.market.map(f[train].groupby('market').dollar_event.mean())
    f.loc[~valid,'constant']=np.nan
    cols=['vol20',*MARKETS]
    scaler=StandardScaler().fit(f.loc[train,cols])
    model=LogisticRegression(C=.1,max_iter=1000).fit(scaler.transform(f.loc[train,cols]),f.loc[train,'dollar_event'])
    f.loc[valid,'vol']=model.predict_proba(scaler.transform(f.loc[valid,cols]))[:,1]
    f['cut_usd']=f.market.map(f[train].groupby('market').loss_usd.quantile(.9))
    assert (f.loc[train,'loss_usd']>f.loc[train,'cut_usd']).eq(f.loc[train,'dollar_event']).all()
    return a,parts,f,pd.DataFrame(checks),ledger


def rolling_threshold(series,part,window):
    # Work on scheduled rows, including missing probabilities.
    past=series.where(part!='train').shift(1).rolling(window,min_periods=(window+1)//2).quantile(.8)
    train=series[part=='train'].quantile(.8)
    fixed=series[part=='match'].quantile(.8)
    fallback=pd.Series(np.where(part=='match',train,fixed),index=part.index)
    return past.fillna(fallback).where(part!='train'),past.isna()&(part!='train')


def thresholds(f):
    for _,g in f.groupby('market'):
        assert np.all(np.diff(g.day)==1)
        for score in ('vol','ml'):
            fixed=g.loc[g.part=='match',score].quantile(.8)
            f.loc[g.index,score+'_fixed']=np.where(g.part=='test',fixed,np.nan)
            for w in (63,126,252):
                q,warm=rolling_threshold(g[score],g.part,w)
                f.loc[g.index,score+str(w)]=q
                f.loc[g.index,score+str(w)+'_warm']=warm.astype(int)
    return f


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        out=ROOT/'results'
        out.mkdir(exist_ok=True)
        before=manifest(out)
        d=bt.prepare_data()
        checks=[]
        for tag in PERIODS:
            a,parts,f,check,ledger=replay(d,tag)
            checks.append(check.assign(period=tag))
        pd.concat(checks).to_csv(out/'baseline_check.csv',index=False)
        print(pd.concat(checks).to_string(index=False))
        assert before==hashes()
