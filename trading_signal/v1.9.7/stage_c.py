from engine97 import *
import warnings
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
S=old.v.prev.S
def labels(c):
    d=c['dd'];x=c['x'];g=c['g'].copy()
    for col in ['allow1','block1','allow5','block5','y1','y1h','y5']:g[col]=np.nan
    maxerr=0
    for part,idx in c['ids'].items():
        b=sb.simulate(d,idx,{'Q':lambda t,h:x[t]})
        pos=b[POS].values
        fee=b.trading_cost.values
        gross=b.gross_pnl.values
        if part=='train':
            daily=fee[1:-1]-gross[2:]
            cuts={'1':np.quantile(-b.net_pnl.values[1:],.9),'1h':np.quantile(daily,.9),
                  '5':np.quantile(np.convolve(daily,np.ones(5),'valid'),.9)}
        def path(t,i,block,H):
            j=t-idx[0];h=pos[j].copy();fees=[];profits=[]
            for k in range(H+1):
                day=t+k;z=x[day].copy()
                if block and k==0:
                    s=np.sign(z[i]);z[i]=s*max(0,s*h[i])
                goal=old.impose(d,day,h,z) if np.isfinite(bt.order_notional(d,day)).all() else h
                after=np.where(d['eligible'][day+1],goal,h)
                unit=np.maximum(abs(d['close'][day+1])*bt.MULT,d['floor'][day])
                fees.append(np.where(after==h,0,abs(after-h)*unit*.0005).sum())
                profits.append(h@(bt.MULT*(d['mark'][day+1]-d['mark'][day])))
                h=after
                if not block:
                    assert np.array_equal(h,pos[j+k+1])
                    assert abs(fees[-1]-fee[j+k+1])<1e-6 and abs(profits[-1]-gross[j+k+1])<1e-6
            loss=sum(fees[:-1])-sum(profits[1:])
            alt=sum(np.subtract(fees,profits))+profits[0]-fees[-1]
            assert abs(loss-alt)<=1e-6
            return loss
        for row in g[g.part.eq(part)&g.entry].itertuples():
            j=row.day-idx[0]
            for H in [1,5]:
                if j+H+1>=len(idx):continue
                allow,block=[path(row.day,row.i,v,H) for v in [False,True]]
                g.loc[row.Index,['allow'+str(H),'block'+str(H)]]=[allow,block]
                for k in (['1','1h'] if H==1 else ['5']):
                    y=max(0,allow-cuts[k]-max(0,block-cuts[k]))
                    g.at[row.Index,'y'+k]=y
                    if k=='1':
                        err=abs(y-max(row.excess_delta,0))
                        assert err<=1e-6,(row.day,row.market,err)
                        maxerr=max(maxerr,err)
    np.testing.assert_allclose(g.y1,g.excess_delta.clip(lower=0),rtol=0,atol=1e-6)
    g['y1']=g.excess_delta.clip(lower=0)
    g['usable_model']=g.usable&g.entry&g[old.v.prev.X].notna().all(axis=1)
    g['common']=g.usable_model&g.y1.notna()&g.y5.notna()
    dump(c['tag']+'_labels',g[['day','date','market','part','entry','usable_model','common','allow1','block1','allow5','block5','y1','y1h','y5',*S]])
    return g,cuts,maxerr
def fit(c,g,cuts):
    tag=c['tag'];models=[];metrics=[];arrays=load(tag+'_arrays')
    use=g.usable_model;score=use&~g.part.eq('train')
    for name,label in [('B1','1'),('B1m','1'),('B1h','1h'),('B5','5')]:
        y=g['y'+label]
        train=g.part.eq('train')&(g.common if name!='B1' else use&y.notna())
        rows=g.loc[train,['day','market',*S]].sort_values(['day','market'])
        digest_x=hashlib.sha256(rows.to_csv(index=False).encode()).hexdigest()
        scale=y[train].mean()
        assert scale>0
        z=StandardScaler().fit(g.loc[train,S])
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            model=PoissonRegressor(alpha=.1,max_iter=1000).fit(z.transform(g.loc[train,S]),y[train]/scale)
        assert model.n_iter_<1000
        p=pd.Series(np.nan,index=g.index)
        p.loc[score]=model.predict(z.transform(g.loc[score,S]))*scale
        assert np.isfinite(p[score]).all()
        if name=='B1':np.testing.assert_allclose(p,c['p'],rtol=0,atol=1e-7)
        else:arrays[name]=thresholds(c,name,p)
        alert=arrays[name][g.day,g.i,0]>=arrays[name][g.day,g.i,1]
        models.append(dict(period=tag,model=name,label=label,n=train.sum(),positive=(y[train]>0).sum(),threshold=cuts[label],
              mean=scale,digest_x=digest_x,iterations=model.n_iter_,intercept=model.intercept_,**dict(zip(S,model.coef_))))
        for part in ['train','match','test']:
            for key,mask in [('own',use&y.notna()),('common',g.common)]:
                for m in M+['two','all']:
                    ok=mask&g.part.eq(part)
                    if m=='two':ok=ok&g.market.ne('CL')
                    elif m!='all':ok=ok&g.market.eq(m)
                    if part=='train':ok=ok&train
                    yy=y[ok]
                    err=p[ok]-yy
                    metrics.append(dict(period=tag,model=name,part=part,scope=key,market=m,n=len(yy),positive=(yy>0).sum(),
                      avg=yy.mean(),mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),mean_mae=(scale-yy).abs().mean(),
                      mean_rmse=np.sqrt(((scale-yy)**2).mean()),capture=y[ok&alert].sum()/yy.sum() if part!='train' and yy.sum()>0 else np.nan))
    assert len(set(r['digest_x'] for r in models[1:]))==1
    dump(tag+'_models',models);dump(tag+'_forecast',metrics);save(tag+'_all',arrays)
def run():
    for tag in TAGS:
        c=load(tag)
        g,cuts,err=labels(c)
        fit(c,g,cuts)
        sim=Sim(c,'test',load(tag+'_all'))
        frames=[sim.run(name) for name in ['B1m','C1m','B1h','B5','C5']]
        dump(tag+'_horizon',pd.concat(frames))
        log(f'C {tag} results_r2/{tag}_labels.csv、{tag}_models.csv，Y1 {g.y1.count()} 筆，最大誤差 USD {err:.4g}，共同訓練列 {sum(g.common&g.part.eq("train"))}。')
    digest('C')
    log('C 通過，共同訓練鍵與特徵雜湊一致，下一步 D。')
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
