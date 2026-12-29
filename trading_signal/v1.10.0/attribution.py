"""Reconcile every 5 bps comparison to market-level gross returns, fees and realized tail days."""
from core import *

def parts(book):
    # Each strategy has its own worst 5% of dates. Split a tie at the boundary equally.
    x=book.net_pnl.to_numpy()/1e4
    mass=len(x)/20
    boundary=np.sort(x)[int(mass)]
    w=(x<boundary).astype(float)
    w[x==boundary]=(mass-w.sum())/(x==boundary).sum()
    w/=mass
    np.testing.assert_allclose(w.sum(),1)
    cols={}
    for asset in ['NQ','GC']:
        gross=book['gross_pnl_'+asset].values/1e4
        cost=book['cost_'+asset].values/1e4
        cols[asset+'_gross']=gross.sum()
        cols[asset+'_cost']=cost.sum()
        cols[asset+'_net']=(gross-cost).sum()
        cols[asset+'_es']=-w@(gross-cost)
    return pd.Series(cols),w

def run():
    rows=[];vols=[];extremes=[]
    for tag in TAGS:
        b=read(tag+'_ledger')
        stats_by_id={}
        for (mode,name),g in b.groupby(['mode','strategy']):
            positions=g.set_index('date')
            stats_by_id[mode,name]=parts(positions)
            r=positions.prior_cov_risk*100
            e=r-positions.target
            vols.append(dict(period=tag,mode=mode,strategy=name,avg=r.mean(),sd=r.std(),bias=e.mean(),
                       mae=e.abs().mean(),rmse=np.sqrt((e*e).mean()),under=(e<0).mean()))
        effects=read('effects').query("period==@tag and case=='5bps'")
        for row in effects.itertuples():
            if row.mode=='dynamic-fixed':
                left,right=('dynamic',row.pair),('fixed',row.pair)
            else:
                left,right=[(row.mode,name) for name in row.pair.split('-')]
            a,x=stats_by_id[left];z,y=stats_by_id[right]
            v=a-z
            for k in ['net','es','cost']:
                np.testing.assert_allclose(v['NQ_'+k]+v['GC_'+k],getattr(row,k),atol=1e-10)
            rows.append(dict(period=tag,mode=row.mode,pair=row.pair,tail_overlap=np.minimum(x,y).sum(),**v))
        for mode in MODES:
            by_mode=b[b['mode']==mode]
            u,v=[by_mode[by_mode.strategy==name].set_index('date') for name in ['B1','V']]
            r=(u.prior_cov_risk-v.prior_cov_risk)*100
            for dt in r.abs().nlargest(5).index:
                extremes.append(dict(period=tag,mode=mode,date=dt,gap=r[dt],
                    **{name+'_'+asset:g.loc[dt,'position_'+asset] for name,g in [('B1',u),('V',v)] for asset in ['NQ','GC']}))
    write('risk_tracking',vols);write('market_effects',rows);write('extremes',extremes)
    print(pd.DataFrame(rows).query("(mode=='dynamic' and pair=='B1-V') or (mode=='dynamic-fixed' and pair=='B1')").round(5).to_string(index=False))
    log('Reconciled the 32 base comparisons to MNQ/MGC costs, returns and contributions to strategy-specific portfolio ES.')
if __name__=='__main__':
    check()
    run()
