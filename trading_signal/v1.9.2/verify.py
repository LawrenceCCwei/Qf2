"""Independent output checks and clean re-run.
Use --all after both refit batches to also rebuild aggregates from the saved draws.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from inputs import ROOT,CAP,MARKETS,digest,hashes
from robustness import collect


def audit(folder):
    def table(name):
        return pd.read_csv(folder/(name+'.csv'))
    ledger=table('ledger')
    summary=table('summary').set_index(['period','strategy'])
    orders=table('orders')
    scores=table('signals')
    assert not orders.duplicated(['period','strategy','market','date']).any()
    assert not scores.duplicated(['period','market','date']).any()
    assert len(summary)==16
    counts={}
    for key,g in ledger.groupby(['period','strategy']):
        size={'main':731,'history':1007}[key[0]]
        assert len(g)==size and g.date.is_monotonic_increasing and g.date.is_unique
        gross=g[['gross_pnl_'+m for m in MARKETS]].sum(axis=1)
        cost=g[['cost_'+m for m in MARKETS]].sum(axis=1)
        np.testing.assert_allclose(g.net_pnl,gross-cost,atol=1e-7,rtol=0)
        v=(gross-cost).values/CAP
        loss=np.sort(-v)[::-1]
        weight=np.clip(len(v)*.05-np.arange(len(v)),0,1)
        equity=1+np.cumsum(v)
        stats=dict(net_pct=100*v.sum(),drawdown_pct=100*np.max(1-equity/np.maximum.accumulate(equity)),
                   es95_pct=100*np.average(loss,weights=weight),risk_pct=100*g.prior_cov_risk.mean(),
                   net_sharpe=v.mean()*np.sqrt(252)/np.std(v,ddof=1) if np.any(v) else np.nan,
                   cost_pct=100*cost.sum()/CAP)
        for k,val in stats.items():
            np.testing.assert_allclose(summary.loc[key,k],val,rtol=0,atol=1e-9,equal_nan=True)
        for m in MARKETS:
            b=orders[(orders.period==key[0])&(orders.strategy==key[1])&(orders.market==m)]
            h=g['position_'+m].values
            assert h[0]==h[-1]==0
            np.testing.assert_array_equal(np.diff(h),b.next_fill)
            np.testing.assert_array_equal(b.held,h[:-1])
            np.testing.assert_array_equal(b.fill_date,g.date.iloc[1:])
        counts['/'.join(key)]=len(v)
    for tag,rows in scores.groupby('period'):
        for m,g in rows.groupby('market'):
            for score in ['vol','ml']:
                for w in [63,126,252]:
                    for t in range(w,len(g)):
                        x=g[score].values[t-w:t]
                        if np.isfinite(x).sum()>=(w+1)//2:
                            q=np.nanquantile(x,.8)
                            assert abs(q-g[score+str(w)].values[t])<1e-10
    a=table('scenario_audit')
    p=a[(a.strategy=='P')&~a.liquidation]
    assert (p.blocked==(p.alert&(p.delta>0))).all()
    assert table('baseline_check').positions_equal.all() and table('future_test').passed.all()
    assert json.loads((folder/'run_manifest.json').read_text(encoding='utf8'))['inputs']==hashes()
    return counts


def run(all_batches=False):
    out=ROOT/'results'
    work=ROOT/'work'
    work.mkdir(exist_ok=True)
    subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],check=True)
    counts=audit(out)
    with TemporaryDirectory(dir=work,prefix='verify_') as name:
        tmp=Path(name)
        subprocess.run([sys.executable,str(ROOT/'study.py'),'--output',name],check=True)
        if all_batches:
            collect(work/'refits',tmp,5000,[20,40])
            collect(work/'labels',tmp,3000,[20,40],True)
        assert audit(tmp)==counts
        files={p.name:digest(p) for p in sorted(tmp.iterdir()) if p.is_file()}
        for filename,value in files.items():
            assert digest(out/filename)==value,filename
        if all_batches:
            assert {p.name for p in out.iterdir() if p.name!='verification.json'}==set(files)
    report=dict(daily_records=counts,sha256=files,verified_files=len(files),
                clean_replay=True,include_refit_aggregates=all_batches,
                note='Refit aggregates use recorded draws. This does not repeat all training perturbations.')
    (out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Clean replay verified',len(files),'files')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    run(parser.parse_args().all)
