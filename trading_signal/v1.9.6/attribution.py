"""Additive paired path attribution, separate from the one-decision interventions."""
from control import *
import numpy as np
import pandas as pd

def weights(x):
    n=len(x)/20
    threshold=np.sort(x)[int(n)]
    lower=x<threshold
    tie=x==threshold
    return (lower+tie*((n-sum(lower))/sum(tie)))/n

def es(x):return -float(weights(x)@x)
def run():
    f=pd.read_csv(RUN/'history_aligned.csv')
    audit=pd.read_csv(RUN/'history_audit.csv')
    for name,k in [('Chosen','alt'),('Amount4','base')]:
        a=audit[audit.strategy==name]
        cols=['date','market','delta','blocked','fallback','n','extra','shadow_increase']
        f=f.merge(a[cols].rename(columns={x:k+'_'+x for x in cols[2:]}),on=cols[:2],how='left',validate='1:1')
    f['reason']=np.select([f.A&f.B&f.fill_change,f.A&f.B&~f.fill_change,
        f.A&(f.base_fallback.eq('short_history')|f.alt_fallback.eq('short_history')),
        f.A&(f.base_delta.le(0)|f.alt_delta.le(0)),f.A&~f.proposal_change,f.A,
        f.B&f.held_change,f.B,f.alert_change,f.fill_change],
        ['signal_target_fill','signal_target_no_fill','short_window','hedge','same_proposal','cap','carried_position','other_target','reference_only','fill_only'],default='unchanged')
    f.to_csv(OUT/'decision_chain.csv',index=False)
    f.loc[f.A|f.B|f.fill_change].to_csv(OUT/'decision_differences.csv',index=False)
    print(f.reason.value_counts())
    cases=[];leave=[];extreme=[];shares=[]
    for tag in ['history','main']:
        df=pd.read_csv(SRC/f'{tag}_ledger.csv')
        z=pd.read_csv(SRC/f'{tag}_observations.csv')
        z=z[(z.part=='test')&z.alpha.isin(['Chosen','Amount4'])]
        ledger={}
        days=set()
        for k in ['Chosen','Amount4']:
            b=df[df.strategy==k].set_index('date')
            ledger[k]=b
            days.update(b.net_pnl.nsmallest(3).index)
            days.update(z[z.alpha==k].groupby('date').ae.sum().nlargest(3).index)
        x,y=ledger['Chosen'],ledger['Amount4']
        assert x.index.equals(y.index)
        diff=pd.DataFrame(index=x.index)
        diff['period']=tag
        for what in ['net_pnl','gross_pnl','trading_cost']:
            diff[what+'_pp']=(x[what]-y[what])/10000
        diff['es_delta_pp']=0.
        for sign,b,label in [(1,x,'alt'),(-1,y,'base')]:
            w=weights(b.net_pnl.values)
            assert np.isclose(w.sum(),1)
            diff[label+'_tail_weight']=w
            diff[label+'_net_pp']=b.net_pnl/10000
            for m in ['NQ','GC']:
                net=(b['gross_pnl_'+m]-b['cost_'+m])/10000
                diff[label+'_'+m]=net
                diff[m+'_es_pp']=diff.get(m+'_es_pp',0)-sign*w*net
                diff['es_delta_pp']-=sign*w*net
        np.testing.assert_allclose(diff.es_delta_pp.sum(),es(x.net_pnl.values/10000)-es(y.net_pnl.values/10000),atol=1e-10)
        for m in ['NQ','GC']:
            diff[m+'_pp']=diff['alt_'+m]-diff['base_'+m]
            diff[m+'_cost_pp']=(x['cost_'+m]-y['cost_'+m])/10000
        np.testing.assert_allclose(diff.net_pnl_pp,diff.NQ_pp+diff.GC_pp,atol=1e-10)
        diff['abs_rank']=diff.net_pnl_pp.abs().rank(ascending=False,method='first')
        total=diff.net_pnl_pp.abs().sum()
        for n in [1,3,5]:
            h=diff[diff.abs_rank<=n]
            shares.append(dict(period=tag,n=n,total_abs_pp=total,abs_share=h.net_pnl_pp.abs().sum()/total if total else np.nan,net_pp=h.net_pnl_pp.sum()))
        cases.append(diff.reset_index())
        for day in sorted(days):
            j=x.index.get_loc(day)
            for lag in [0,1,2]:
                if j<lag:continue
                d=x.index[j-lag]
                g=f if tag=='history' else pd.read_csv(RUN/'main_aligned.csv')
                extreme.append(g[g.date==d].assign(period=tag,anchor=day,decision_lag=lag,
                    anchor_alt_net=x.net_pnl.iloc[j],anchor_base_net=y.net_pnl.iloc[j]))
        for exc in ['none','NQ','GC','CL',*sorted(set(x.index.str[:4]))]:
            values={}
            for k,b in ledger.items():
                h=b[~b.index.str.startswith(exc)]
                net=h.net_pnl.copy()
                if exc in ['NQ','GC','CL']:net-=h['gross_pnl_'+exc]-h['cost_'+exc]
                a=net.values/10000
                g=z[(z.alpha==k)&~z.date.str.startswith(exc)&z.market.ne(exc)]
                values[k]=np.array([a.sum(),es(a),np.sqrt(252)*a.mean()/a.std(ddof=1),g.ae.mean(),np.sqrt((g.ae**2).mean())])
            leave.append(dict(period=tag,exclude=exc,**dict(zip(['net_pp','es_pp','sr','mae_usd','rmse_usd'],values['Chosen']-values['Amount4']))))
    pd.concat(cases).to_csv(OUT/'daily_effects.csv',index=False)
    pd.concat(extreme).to_csv(OUT/'extreme_union.csv',index=False)
    pd.DataFrame(leave).to_csv(OUT/'leave_one.csv',index=False)
    pd.DataFrame(shares).to_csv(OUT/'concentration.csv',index=False)
    y=pd.concat(cases)
    y['year']=y.date.str[:4]
    y.groupby(['period','year'])[['net_pnl_pp','gross_pnl_pp','trading_cost_pp','es_delta_pp','NQ_pp','GC_pp','NQ_es_pp','GC_es_pp','NQ_cost_pp','GC_cost_pp']].sum().to_csv(OUT/'year_market.csv')
    print(pd.DataFrame(shares))
if __name__=='__main__':run()
