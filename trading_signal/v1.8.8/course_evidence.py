"""Rebuild submission exhibits from daily results without model selection."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent / 'results'
NAVY, TEAL, RED = '#10283b', '#007568', '#ae411d'
plt.rcParams.update({'font.size': 12, 'text.color': NAVY, 'axes.labelcolor': NAVY,
                    'axes.spines.top': False, 'axes.spines.right': False})


def attribution():
    ledger = pd.read_csv(OUT/'ledger.csv', parse_dates=['date'])
    pnl = ledger.pivot(index='date', columns='strategy', values='net_pnl') / 10000
    series = pnl[['ML','Momentum63']].cumsum()
    series['gap_pp'] = series.ML - series.Momentum63
    series.to_csv(OUT/'cumulative_gap.csv', float_format='%.9f', lineterminator='\n')
    idx = series.index
    active = ledger.loc[ledger.strategy.eq('ML')].set_index('date').filter(like='position_').ne(0).any(axis=1)
    last = active[active].index.max()
    assert len(idx) == 731 and last == pd.Timestamp('2026-02-25') and (idx > last).sum() == 190
    assert idx[-41] == pd.Timestamp('2026-09-30') and (pnl.ML.loc[idx>last].iloc[1:] == 0).all()
    tail = ledger.loc[ledger.date.isin(idx[-40:])].copy()
    groups = tail.groupby('strategy')
    by_market = pd.DataFrame({m: (groups['gross_pnl_'+m].sum()-groups['cost_'+m].sum()) / 10000
                              for m in ['NQ','GC','CL']})
    np.testing.assert_allclose(by_market.sum(axis=1),pnl.tail(40).sum().reindex(by_market.index),atol=1e-9)
    by_market.to_csv(OUT/'last40_pp.csv',float_format='%.9f', lineterminator='\n')
    fig, ax = plt.subplots(figsize=(11,4.6),layout='constrained')
    ax.axvspan(idx[-41],idx[-1],color='#fce4cf')
    ax.axhline(0,color=NAVY,lw=1)
    ax.axvline(last,color=TEAL,ls='--',lw=1.3)
    ax.plot(idx,series.gap_pp,color=NAVY,lw=2)
    ax.set(xlim=(idx[0],idx[-1]),ylabel='Cumulative gap (percentage points)')
    ax.set_xticks(pd.date_range('2024-01-01','2026-10-01',freq='6MS'),labels=['Jan 24','Jul 24','Jan 25','Jul 25','Jan 26','Jul 26'])
    ax.text(last,.98,'Last ML position   \n25 Feb 2026   ',ha='right',va='top',transform=ax.get_xaxis_transform(),color=TEAL)
    for i,dy in [(-41,-32),(-1,12)]:
        v=series.gap_pp.iloc[i]
        ax.annotate(f'{idx[i]:%d %b}  {v:+.3f} pp', (idx[i],v),xytext=(-30 if i==-41 else -8,dy),textcoords='offset points',ha='right',color=RED,weight='bold')
    ax.margins(y=.29)
    ax.set_title('ML minus 63-day momentum                                 Final 40 sessions shaded',loc='left',pad=12)
    fig.savefig(OUT/'cumulative_gap.png',dpi=160)
    plt.close(fig)


def sensitivity():
    df = pd.read_csv(OUT/'threshold_sweep.csv')
    t = df.pivot(index='threshold_2024',columns='threshold_2026',values='net_sharpe')
    chosen = pd.read_csv(OUT/'selection.csv').set_index('year').threshold
    perf = pd.read_csv(OUT/'summary.csv').set_index('strategy').net_sharpe
    r,c = t.index.get_loc(chosen[2024]),t.columns.get_loc(chosen[2026])
    np.testing.assert_allclose(t.iloc[r,c],perf.ML)
    assert t.shape==(9,9) and t.notna().all().all() and chosen[2025]==0
    fig, ax=plt.subplots(figsize=(12.5,5.5),layout='constrained')
    ax.imshow(t,aspect='auto',cmap='BrBG',norm=matplotlib.colors.TwoSlopeNorm(perf.Momentum63,vmin=.35,vmax=1.35))
    for (i,j),v in np.ndenumerate(t.values):
        ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if v<.51 or v>1.09 else NAVY)
    ax.set_xticks(range(9),labels=[f'{x:.3%}' for x in t.columns],fontsize=12)
    ax.set_yticks(range(9),labels=[f'{x:.3%}' for x in t.index],fontsize=12)
    ax.add_patch(Rectangle((c-.48,r-.48),.96,.96,fill=False,ec='#ff6530',lw=3))
    ax.set(xlabel='2026 probability threshold',ylabel='2024 probability threshold')
    ax.set_title('Net Sharpe      •      Original cutoffs outlined in orange      •      Momentum 0.725',pad=10)
    fig.savefig(OUT/'threshold_sweep.png',dpi=160)
    plt.close(fig)
    print('Above momentum:',(t>perf.Momentum63).sum().sum(),'Median:',df.net_sharpe.median())


def classifier():
    f=pd.read_csv(OUT/'forecasts.csv')
    gold=f[(f.market=='GC') & f.date.str.startswith('2026')]
    assert len(gold)==227 and gold.K.eq(0).all()
    f=f.dropna(subset=['label','probability'])
    m=pd.read_csv(OUT.parents[1]/'v1.8.9/results/metrics.csv')
    m=m[(m.scope=='all') & (m.group=='total') & (m.h==1)].set_index('model')
    assert len(f)==1989
    np.testing.assert_allclose([roc_auc_score(f.label,f.probability),((f.label-f.probability)**2).mean()],
                               m.loc['calibrated',['auc','brier']].to_numpy(float))
    print(m[['n','auc','brier']])


if __name__=='__main__':
    attribution()
    sensitivity()
    classifier()
