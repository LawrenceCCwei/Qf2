from control import *
sys.path.insert(0,str(OLD))
import run as old
from inputs import bt,sb
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits

def read(tag,key):return pd.read_csv(SRC/f'{tag}_{key}.csv')

def panel(tag):
    f=read(tag,'signals')
    orders=read(tag,'orders')
    keys=['date','market']
    assert not f.duplicated(keys).any()
    f['has_score']=f.original.notna()
    assert (f.has_score==f.selected.notna()).all()
    f['has_label']=f.excess_delta.notna()
    f['score_change']=(f.original-f.selected).abs()>1e-8
    f['alert_change']=f.flag_original!=f.flag_selected
    f['A']=f.alert_change&f.market.ne('CL')
    for name,k in [('Amount4','base'),('Chosen','alt')]:
        o=orders[orders.strategy==name].drop(columns=['strategy','day'])
        f=f.merge(o.rename(columns={x:k+'_'+x for x in o if x not in keys}),on=keys,how='left',validate='1:1')
    f['B']=f.base_target.ne(f.alt_target)&f.base_target.notna()
    f['fill_change']=f.base_next_fill.ne(f.alt_next_fill)&f.base_next_fill.notna()
    f['held_change']=f.base_held.ne(f.alt_held)&f.base_held.notna()
    f['proposal_change']=f.base_proposed.ne(f.alt_proposed)&f.base_proposed.notna()
    f['overlap']=np.select([f.A&f.B,f.A,f.B,f.alert_change],['both','A_only','B_only','CL'],default='neither')
    row=dict(period=tag,scored=f.has_score.sum(),labelled=(f.has_score&f.has_label).sum(),
        changed=f.score_change.sum(),alerts=f.alert_change.sum(),A=f.A.sum(),B=f.B.sum(),
        both=(f.A&f.B).sum(),A_only=(f.A&~f.B).sum(),B_only=(~f.A&f.B).sum(),
        fills=f.fill_change.sum(),holding_days=f.loc[f.held_change,'date'].nunique())
    print(row,flush=True)
    exp=read(tag,'ledger')
    if tag=='history':
        assert [row[x] for x in ['changed','labelled','alerts','A','B','fills','holding_days']]==[929,928,93,61,61,97,59]
    else:assert not any(row[x] for x in ['changed','alerts','A','B','fills','holding_days'])
    return f,row

def prepare():
    with stage('核對基準及分歧鍵','雙向重播') as c,threadpool_limits(limits=1):
        data=bt.prepare_data()
        mult=bt.MULT.copy()
        cases=[]
        for tag in ['main','history']:
            bt.MULT=mult
            dd,x,idx,g,fit,e,b,o,p,q=old.prepare(data,tag,WORK)
            chosen,cut=old.predict(g,fit,fit['alpha'])
            e.flags['Chosen']=np.zeros_like(x,dtype=bool)
            e.flags['Chosen'][g.day,g.i]=chosen>=cut
            signals,row=panel(tag)
            assert fit['alpha']==(.1 if tag=='main' else .01)
            fresh,ord2,audit=e.run(idx,['Chosen','Amount4'],detail=True)
            for name in ['Chosen','Amount4']:
                r=read(tag,'ledger').query('strategy==@name')
                h=fresh[fresh.strategy==name]
                assert r.date.tolist()==h.date.tolist()
                np.testing.assert_array_equal(r[sb.POSITION],h[sb.POSITION])
                for col in ['net_pnl','trading_cost','gross_pnl']:
                    np.testing.assert_allclose(r[col],h[col],atol=1e-6,rtol=0)
                od=read(tag,'orders').query('strategy==@name').sort_values(['day','market'])
                ne=ord2[ord2.strategy==name].sort_values(['day','market'])
                for col in ['target','next_fill','held']:np.testing.assert_array_equal(od[col],ne[col])
            cases.append(row)
            if c.has(tag):continue
            g['valid']=g.usable&g.entry&g[old.v.prev.X].notna().all(axis=1)&g.excess_delta.notna()
            cols=['date','day','market','part','valid','excess_delta',*old.v.prev.S]
            inputfile=RUN/(tag+'.csv')
            g[cols].to_csv(inputfile,index=False)
            eventfile=RUN/(tag+'_aligned.csv')
            signals.to_csv(eventfile,index=False)
            af=RUN/(tag+'_audit.csv')
            audit.to_csv(af,index=False)
            paths=[inputfile,eventfile,af]
            if tag=='history':
                path=RUN/'reference.npz'
                np.savez_compressed(path,idx=idx,target=e.target,Chosen=e.flags['Chosen'],Amount4=e.flags['Amount4'])
                paths.append(path)
            c.commit(tag,paths,'核對下一段')
        bt.MULT=mult
        pd.DataFrame(cases).to_csv(OUT/'alignment.csv',index=False)
if __name__=='__main__':prepare()
