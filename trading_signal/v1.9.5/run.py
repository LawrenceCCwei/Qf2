"""Frozen v1.9.4 baseline, matching-year selection, then execution."""
from pathlib import Path
import sys, json, hashlib, warnings, argparse
import pandas as pd
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_poisson_deviance
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'v1.9.4'
sys.path.insert(0,str(OLD))
import study as v
from extra import blocks
from inputs import bt,sb
from risk import Engine,Scenarios
from postcap import impose

def check():
    refs=json.loads((OLD/'results/audit.json').read_text())
    for name,h in refs.items():
        assert hashlib.sha256((OLD/name).read_bytes()).hexdigest()==h,name
    return len(refs)

def engine(d,a,f):
    return Engine(d,a,f,Scenarios(d),pd.DataFrame(dict(enabled=[False]*3,p80=[0.]*3)))

def metrics(y,p):
    return dict(mae=abs(y-p).mean(),rmse=np.sqrt(((y-p)**2).mean()),dev=mean_poisson_deviance(y,p))

def errors(g,mask,p,alpha,part,out):
    h=g.loc[mask,['date','day','market','i','excess_delta','aligned','limit','room']].copy()
    h['y']=h.excess_delta.clip(lower=0)
    h['prediction']=p
    h['ae']=abs(h.y-h.prediction)
    daily=h.groupby('date').ae.sum().sort_values(ascending=False,kind='stable')
    top=daily.head(3)
    h['rank']=h.date.map({day:i+1 for i,day in enumerate(top.index)})
    keep=h['rank'].isna()
    row=dict(part=part,alpha=alpha,n=len(h),events=(h.y>0).sum(),days=len(daily),
        top3_share=top.sum()/daily.sum(),mae_without3=h.ae[keep].mean(),
        rmse_without3=np.sqrt((h.ae[keep]**2).mean()),**metrics(h.y,h.prediction))
    out.append(h.assign(alpha=alpha,part=part))
    return row

def select(g,period):
    mask=g.usable&g.entry&g[v.prev.X].notna().all(axis=1)&g.excess_delta.notna()
    tr=mask&g.part.eq('train')
    ma=mask&g.part.eq('match')
    y=g.excess_delta.clip(lower=0)
    scale=y[tr].mean()
    z=v.StandardScaler().fit(g.loc[tr,v.prev.S])
    rows=[];weights=[];models={};detail=[]
    ref=errors(g,ma,scale,'mean','match',detail)
    rows.append(ref)
    for alpha in [.01,.1,1.]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always',ConvergenceWarning)
            lr=v.PoissonRegressor(alpha=alpha,max_iter=1000).fit(z.transform(g.loc[tr,v.prev.S]),y[tr]/scale)
        conv=not any(issubclass(a.category,ConvergenceWarning) for a in w) and lr.n_iter_<1000
        models[alpha]=lr
        p=lr.predict(z.transform(g.loc[ma,v.prev.S]))*scale
        row=errors(g,ma,p,alpha,'match',detail)
        # At the optimum an unpenalised intercept balances fitted and observed totals.
        residual=lr.predict(z.transform(g.loc[tr,v.prev.S])).mean()-1
        assert abs(residual)<.001
        row.update(converged=conv,iterations=lr.n_iter_,intercept_residual=residual,
                   train_n=tr.sum(),train_positive=(y[tr]>0).sum(),scale=scale)
        rows.append(row)
        weights.append(dict(alpha=alpha,intercept=lr.intercept_,**dict(zip(v.prev.S,lr.coef_))))
    base=rows[2]
    assert base['alpha']==.1 and base['converged']
    options=[r for r in rows[1:] if r['converged'] and r['events'] and r['mae']<base['mae'] and r['rmse']<=base['rmse']]
    best=min(options,key=lambda r:(r['mae'],abs(r['alpha']-.1))) if options else base
    for r in rows: r['selected']=r is best
    return dict(alpha=best['alpha'],reason='lower MAE and no higher RMSE' if options else 'no eligible improvement',
                models=models,z=z,scale=scale,rows=pd.DataFrame(rows),coef=pd.DataFrame(weights),detail=detail)

def predict(g,fit,alpha):
    use=g.usable&g.entry&g[v.prev.X].notna().all(axis=1)&g.part.ne('train')
    p=pd.Series(np.nan,index=g.index)
    p.loc[use]=fit['models'][alpha].predict(fit['z'].transform(g.loc[use,v.prev.S]))*fit['scale']
    cut=pd.Series(np.nan,index=g.index)
    for m,h in g.groupby('market'):
        x=p.loc[h.index]
        q=x.shift(1).rolling(252,min_periods=15).quantile(.8)
        cut.loc[h.index]=q.fillna(x[h.part=='match'].quantile(.8)).where(h.part=='test')
    return p,cut

def prepare(d,tag,out):
    a,parts,f,_,_=v.replay(d,tag)
    bt.MULT=bt.MULT/10
    f=v.thresholds(f)
    x=a*10*.775
    dd=dict(d,dollar_changes=d['dollar_changes']/10,cov=d['cov']/100,floor=d['floor']/10)
    g=v.prev.build(dd,parts,f,x,Scenarios(dd))
    for group,ids in parts.items():
        assert g.loc[g.part.eq(group)&g.excess_delta.notna(),'day'].max()+2<=ids[-1]
    idx=parts['test']
    real,_=v.micro(dd,idx)
    two=x.copy();two[:,2]=0
    e=engine(real,two,g)
    v.prev.estimate(g,e)
    fit=select(g,tag)
    p,q=predict(g,fit,.1)
    test=g.part.eq('test')
    orig=pd.read_csv(OLD/f'results/{tag}_signals.csv')
    np.testing.assert_allclose(p[test],orig.prediction_Amount4,atol=1e-7,rtol=0,equal_nan=True)
    e.flags['Amount4']=np.zeros_like(x,dtype=bool)
    e.flags['Amount4'][g.day,g.i]=p>=q
    b,o,_=e.run(idx,['Amount4','Tstate','V'],detail=True)
    ref=pd.read_csv(OLD/f'results/{tag}_ledger.csv').query("case=='micro2' and sizing=='fixed'")
    checks=[]
    for k,h in b.groupby('strategy'):
        r=ref[ref.strategy==k]
        assert h.date.tolist()==r.date.tolist()
        np.testing.assert_array_equal(h[sb.POSITION],r[sb.POSITION])
        checks.append(dict(strategy=k,n=len(h),positions_equal=True))
        for c in ['net_pnl','trading_cost','gross_pnl']:
            err=max(abs(h[c].values-r[c].values))
            assert err<=1e-6
            checks[-1][c]=err
    for name,tab in [('baseline',pd.DataFrame(checks)),('selection',fit['rows']),('coefficients',fit['coef'])]:
        tab.to_csv(out/f'{tag}_{name}.csv',index=False)
    print(tag,'baseline verified',fit['rows'][['alpha','n','events','mae','rmse','selected']].to_string(index=False),flush=True)
    return dd,x,idx,g,fit,e,b,o,p,q

def execute(context,tag,out,alpha):
    dd,x,idx,g,fit,e,b,o,p,q=context
    assert fit['alpha']==alpha
    pred,cut=predict(g,fit,alpha)
    e.flags['Chosen']=np.zeros_like(x,dtype=bool)
    e.flags['Chosen'][g.day,g.i]=pred>=cut
    new,orders,_=e.run(idx,['Chosen'],detail=True)
    book=pd.concat([b,new],ignore_index=True)
    orders=pd.concat([o,orders],ignore_index=True)
    test=g.part.eq('test')
    mask=test&p.notna()&g.excess_delta.notna()
    assert (int(mask.sum()),int((g.excess_delta[mask]>0).sum()))=={'main':(560,49),'history':(928,76)}[tag]
    rows=[errors(g,mask,val,k,'test',fit['detail']) for k,val in [('mean',fit['scale']),('Amount4',p[mask].values),('Chosen',pred[mask].values)]]
    sig=g.loc[test,['date','market','day','entry','excess_delta']].assign(original=p,selected=pred,cut_original=q,cut_selected=cut,flag_original=p>=q,flag_selected=pred>=cut)
    err=pd.concat(fit['detail'])
    top=err[err['rank'].notna()].copy()
    # Rebuild the original reference proposals for both match and evaluation.
    traces=[]
    for part in ['match','test']:
        ids=g.loc[g.part==part,'day'].unique()
        z=sb.simulate(dd,ids,{'Q':lambda t,h:x[t]})
        for t in top.loc[top.part==part,'day'].unique():
            h=z[sb.POSITION].values[t-ids[0]]
            yes=impose(dd,t,h,x[t])
            for i,m in enumerate(bt.MARKETS):
                veto=x[t].copy();side=np.sign(veto[i])
                veto[i]=side*max(0,side*h[i])
                no=impose(dd,t,h,veto)
                traces.append(dict(day=t,market=m,held=h[i],proposal=x[t,i],allowed=','.join(map(str,yes)),veto=','.join(map(str,no))))
    top=top.merge(pd.DataFrame(traces),on=['day','market'],validate='m:1')
    for name,tab in [('ledger',book),('orders',orders),('signals',sig),('errors',pd.DataFrame(rows)),('largest',top),('observations',err)]:
        tab.to_csv(out/f'{tag}_{name}.csv',index=False)
    if tag=='main':
        import extra
        extra.OUT=out
        tape,segs=blocks(dd,idx)
        assert sum(map(len,segs))==117
        ee=engine(tape,x,g)
        ee.flags=e.flags
        ep=pd.concat([ee.run(s,['Amount4','Chosen'],detail=True)[0].assign(segment=j) for j,s in enumerate(segs)])
        ref=pd.read_csv(OLD/'results/episodes.csv').query("case=='micro3' and strategy=='Amount4'")
        np.testing.assert_allclose(ep.loc[ep.strategy=='Amount4','net_pnl'],ref.net_pnl,atol=1e-6,rtol=0)
        ep.to_csv(out/'episodes.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='results')
    out=(ROOT/parser.parse_args().out).resolve()
    assert ROOT in out.parents
    out.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        print('Checked source hashes',check(),flush=True)
        d=bt.prepare_data()
        mult=bt.MULT
        contexts={}
        try:
            for tag in v.PERIODS:
                bt.MULT=mult
                # Only switch to small contracts after generating the reference inputs.
                contexts[tag]=prepare(d,tag,out)
            lock={t:{k:c[4][k] for k in ['alpha','reason']} for t,c in contexts.items()}
            path=out/'locked.json'
            path.write_text(json.dumps(lock,indent=2),encoding='utf8')
            bt.MULT=mult/10
            for tag,c in contexts.items():
                execute(c,tag,out,json.loads(path.read_text())[tag]['alpha'])
        finally: bt.MULT=mult
        check()
        from evaluate import evaluate
        evaluate(out)
