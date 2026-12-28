from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT.parent/'v1.8.8'))
import signal_backtest as sb
bt=sb.bt


def stress(d,ledger,a,b,tag):
    idx=d['test_idx']
    moves=d['mark'][idx]/d['mark'][idx-1]-1
    df=ledger.pivot(index='date',columns='strategy',values='net_pnl')*100/bt.CAPITAL
    assert list(df.index)==list(d['calendar'][idx].strftime('%Y-%m-%d'))
    rows=[]
    for scope,r in [('NQ',moves[:,0]),('Any',moves.min(1))]:
        for cut in [.015,.02,.03]:
            crash=r<=-cut
            for y in [0,2024,2025,2026]:
                sample=(d['calendar'][idx].year==y) if y else np.ones(len(idx),bool)
                for flag in [True,False]:
                    x=df[sample & (crash==flag)]
                    rows.append(dict(scope=scope,cut=cut,year=y,crash=flag,n=len(x),
                                  pct_a=x[a].sum(),pct_b=x[b].sum(),delta_pp=(x[a]-x[b]).sum(),
                                  avg_bp=100*(x[a]-x[b]).mean(),better=(x[a]>x[b]).sum()))
    pd.DataFrame(rows).to_csv(OUT/(tag+'_stress.csv'),index=False)


def original(d):
    ledger=pd.read_csv(sb.OUT/'ledger.csv')
    stress(d,ledger,'ML','Momentum63','old')
    z=pd.read_csv(sb.OUT/'decisions.csv')
    q=z[z.strategy=='Q95'].copy()
    s=np.sign(q.base)
    held=np.maximum(0,s*q.held)
    f=pd.read_csv(sb.OUT/'forecasts.csv')
    mask=q.label.notna()
    rows=[]
    for name,cond in [('scorable',mask),('positive_K',q.K>0),('room',q.K>held),
                      ('target_increase',s*q.target>held),('passed',q.ml_pass)]:
        mask=mask & cond
        x=q[mask]
        rows.append(dict(stage=name,n=len(x),days=x.date.nunique(),long=(x.base>0).sum(),
                         short=(x.base<0).sum(),flat=(x.held==0).sum()))
    assert f.label.notna().sum()==1989 and rows[-2]['n']==106 and rows[-1]['n']==67
    pd.DataFrame(rows).to_csv(OUT/'old_funnel.csv',index=False)
    m=z[(z.strategy=='ML')&(z.next_fill!=0)].copy()
    after=m.held+m.next_fill
    m['kind']=np.select([m.liquidation,m.held==0,after==0,after*m.held<0,abs(after)>abs(m.held)],
                         ['liquidate','open','exit','reverse','add'],default='reduce')
    m['side']=np.sign(after)
    m.groupby(['kind','side']).size().to_csv(OUT/'old_fills.csv')
    assert len(m)==160


if __name__=='__main__':
    original(bt.prepare_data())
