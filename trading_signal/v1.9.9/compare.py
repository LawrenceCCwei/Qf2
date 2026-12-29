"""Compact review of frozen experiments. Does not train or select on new data."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ACTIVE = ('Q', 'V', 'B1', 'P85')
OUTPUT = ROOT / 'results'
SOURCES = {7: ('results_r2', 'verification.json'), 8: ('results', 'audit.json')}

def read(version, name):
    folder, manifest = SOURCES[version]
    base = ROOT.parent / f'v1.9.{version}'
    path = base / folder / (name + '.csv')
    expected = json.loads((base / manifest).read_text(encoding='utf8'))
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected[path.relative_to(base).as_posix()]:
        raise ValueError(f'Input changed: {path}')
    return pd.read_csv(path)

def stats(frame):
    x = frame.net_pnl.to_numpy() / 10000
    weights = np.clip(len(x) * .05 - np.arange(len(x)), 0, 1)
    equity = 100 + x.cumsum()
    peak = np.maximum.accumulate(np.r_[100, equity])[1:]
    pos = frame[['position_NQ','position_GC']].to_numpy()
    opened = np.maximum(0, abs(pos[1:]) - np.maximum(0, np.sign(pos[1:])*pos[:-1]))
    assert not frame.position_CL.any() and not pos[[0,-1]].any()
    return dict(net=x.sum(), es=-np.sort(x)@weights/weights.sum(),
                sr=np.sqrt(252)*x.mean()/x.std(ddof=1), risk=100*frame.prior_cov_risk.mean(),
                cost=frame.trading_cost.sum()/10000, mdd=100*np.max(1-equity/peak),
                fills=np.count_nonzero(opened), units=opened.sum())

def main():
    roster, contrasts, decisions = [], [], []
    scan = read(8,'thresholds')
    for tag in ['history','main']:
        old = read(7,tag+'_ledger')
        new = read(8,tag+'_ledger')
        common = read(8,tag+'_common')
        ref = read(7,tag+'_metrics')
        base = old[(old['mode']=='fixed') & old.strategy.eq('B1')]
        check = new[new.q==80]
        keys = ['position_NQ','position_GC','net_pnl','trading_cost','prior_cov_risk']
        assert check.date.tolist()==base.date.tolist()
        np.testing.assert_allclose(check[keys],base[keys],atol=1e-6,rtol=0)
        assert common.valid.all() and common.room.eq(1).all()
        assert not (common.blocked_85 & ~common.blocked_80).any()
        assert np.array_equal(common.binary.eq(0),common.blocked_80)
        for model, blocked in [('B1',common.blocked_80),('J1',common.jump.eq(0)),('P85',common.blocked_85)]:
            frame = new[new.q==85] if model=='P85' else old[(old['mode']=='fixed') & old.strategy.eq(model)]
            decisions.append(dict(period=tag,model=model,opportunities=len(common),blocked=blocked.sum(),
                                  actual_add_market_days=stats(frame)['fills']))
        for mode in ['fixed','matched']:
            scores = {}
            for name in ACTIVE:
                if name=='P85':
                    frame = new[new.q==85]
                    target = scan[(scan.period==tag)&scan.q.eq(85)].iloc[0]
                    k = .775
                else:
                    frame = old[(old['mode']==mode)&old.strategy.eq(name)]
                    target = ref[(ref['mode']==mode)&ref.strategy.eq(name)&ref.case.eq('5bps')].iloc[0]
                    k = target.k
                assert frame.date.tolist()==base.date.tolist() and frame.date.is_unique
                row = stats(frame)
                for metric in ['net','es','sr','risk','cost','mdd']:
                    np.testing.assert_allclose(row[metric],target[metric],atol=1e-8,rtol=0)
                scores[name] = row
                roster.append(dict(period=tag,mode=mode,strategy=name,k=k,**row))
            for left,right in [('B1','Q'),('B1','V'),('P85','B1'),('P85','V')]:
                diff = {key:scores[left][key]-scores[right][key] for key in scores[left]}
                contrasts.append(dict(period=tag,mode=mode,pair=left+'-'+right,
                                      risk_within_limit=abs(diff['risk'])<=.25,**diff))
    OUTPUT.mkdir(exist_ok=True)
    for name,rows in [('lineup',roster),('contrast',contrasts),('candidate_review',decisions)]:
        pd.DataFrame(rows).to_csv(OUTPUT/(name+'.csv'),index=False)
    print('Verified 16 rows against upstream metrics. P85 remains fixed in both views.')
    print(pd.DataFrame(contrasts).query("pair=='B1-V' or pair=='P85-V'").round(5).to_string(index=False))

if __name__=='__main__':
    main()
