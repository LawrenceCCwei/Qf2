"""Independent arithmetic of the original historical paths. No engine calls."""
from baseline import *
from resample import COLS
from inputs import MARKETS
from fractions import Fraction

def es(x):
    count=len(x)*.05
    k=int(count)
    losses=sorted(-x,reverse=True)
    return (sum(losses[:k])+losses[k]*(count-k))/count

def limit(q,tradable,cov):
    choices={Fraction(0),Fraction(1)}
    for v in abs(q[tradable]):
        choices.update(Fraction(i,int(v)) for i in range(1,int(v)))
    best=None
    for frac in sorted(choices,reverse=True):
        a=np.array([int(int(v)*frac) if ok else v for v,ok in zip(q,tradable)],int)
        sigma=np.sqrt(max(0,252*a@cov@a))/10000
        if best is None or sigma<best[0]:best=sigma,a
        if sigma<=10:return a,sigma
    return best[1],best[0]

def run():
    with stage('獨立驗算分數、預警、首單位風險及持倉','逐批驗證與撰寫報告') as c,threadpool_limits(limits=1):
        if c.has('manual'):return
        d=bt.prepare_data()
        _,_,_,panel,*_=old.prepare(d,'history',WORK)
        usable=panel.usable&panel.entry&panel[old.v.prev.X].notna().all(axis=1)
        ref=np.load(RUN/'reference.npz')
        idx=ref['idx']
        dd=dict(d,dollar_changes=d['dollar_changes']/10,cov=d['cov']/100,floor=d['floor']/10)
        real,_=old.v.micro(dd,idx)
        g=pd.read_csv(RUN/'history.csv')
        train=g[g.valid&g.part.eq('train')]
        mean=train[COLS].mean().values
        sd=train[COLS].std(ddof=0).values
        scale=train.excess_delta.clip(lower=0).mean()
        sig=read('history','signals')
        coeff=read('history','coefficients')
        b=read('history','ledger')
        o=read('history','orders')
        rows=[];terms=[]
        for name,alpha,label in [('Chosen',.01,'selected'),('Amount4',.1,'original')]:
            fit=coeff[coeff.alpha==alpha].iloc[0]
            history={};score={};cut={};cnt={}
            for i,m in enumerate(MARKETS):
                a=g[g.market==m]
                valid=usable[panel.market==m]
                z=(a[COLS].values-mean)/sd
                contrib=z*fit[COLS].values
                pred=scale*np.exp(contrib.sum(1)+fit.intercept)
                pred[~valid.values]=np.nan
                match=pred[a.part=='match']
                roll=np.r_[match,pred[a.part=='test']]
                q0=np.nanquantile(match,.8)
                for j,t in enumerate(idx):
                    at=len(match)+j
                    vals=roll[at-252:at] if at>=252 else roll[:at]
                    n=np.isfinite(vals).sum()
                    score[t,i]=roll[at];cnt[t,i]=n
                    cut[t,i]=np.nanquantile(vals,.8) if n>=15 else q0
                    if np.isfinite(roll[at]):
                        terms.append(dict(strategy=name,market=m,day=t,date=real['calendar'][t].strftime('%Y-%m-%d'),
                            log_scale=np.log(scale),intercept=fit.intercept,score=roll[at],**dict(zip(COLS,contrib[-len(idx)+j]))))
                expected=sig[sig.market==m]
                for arr,col in [(score,label),(cut,'cut_'+label)]:
                    np.testing.assert_allclose([arr[t,i] for t in idx],expected[col],rtol=1e-8,atol=1e-7)
            h=b[b.strategy==name].reset_index(drop=True)
            held=np.zeros(3,int)
            for j,t in enumerate(idx[:-1]):
                candidate=ref['target'][t].astype(int)
                ok=real['eligible'][t]
                notion=np.maximum(abs(real['mark'][t])*bt.MULT,real['floor'][t])
                changes=real['dollar_changes'][t-251:t+1]
                changes=changes[np.isfinite(changes).all(1)]
                proposed=candidate.copy()
                delta=np.full(3,np.nan)
                for i,m in enumerate(MARKETS):
                    s=np.sign(candidate[i])
                    aligned=max(0,s*held[i])
                    if ok[i] and abs(candidate[i])>aligned and len(changes)>=180:
                        h0=held.copy();h0[i]=aligned*s
                        h1=h0.copy();h1[i]+=s
                        delta[i]=es(changes@h1)-es(changes@h0)
                        if score[t,i]>=cut[t,i] and delta[i]>0:proposed[i]=s*aligned
                if np.isfinite(notion).all():
                    admitted=np.sign(proposed)*np.minimum(abs(proposed),np.floor(750000/notion)).astype(int)
                    if abs(admitted)@notion>1500000:
                        admitted=(admitted*(1500000/(abs(admitted)@notion))).astype(int)
                    target,sigma=limit(np.where(ok,admitted,held),ok,real['cov'][t])
                else:
                    proposed=admitted=np.full(3,np.nan)
                    target,sigma=held.copy(),np.nan
                    delta[:]=np.nan
                after=np.where(real['eligible'][t+1],target,held)
                if j==len(idx)-2:after[:]=0
                fill=after-held
                unit=np.maximum(abs(real['close'][t+1])*bt.MULT,real['floor'][t])
                fees=np.where(fill!=0,abs(fill)*unit*.0005,0.)
                gross=held*bt.MULT*(real['mark'][t+1]-real['mark'][t])
                assert np.array_equal(after,h.loc[j+1,sb.POSITION].values)
                assert abs(gross.sum()-fees.sum()-h.net_pnl.iloc[j+1])<1e-6,(j,held,fill,unit,gross,fees,h.net_pnl.iloc[j+1])
                for i,m in enumerate(MARKETS):
                    rows.append(dict(strategy=name,date=h.date[j],fill_date=h.date[j+1],day=t,market=m,
                        score=score[t,i],cut=cut[t,i],observations=cnt[t,i],alert=score[t,i]>=cut[t,i],
                        delta_usd=delta[i],held=held[i],candidate=candidate[i],proposed=proposed[i],
                        order_unit=notion[i],admitted=admitted[i],target=target[i],risk_pct=sigma,
                        next_fill=fill[i],fill_unit=unit[i],cost=fees[i],next_gross_usd=gross[i]))
                held=after
        a=pd.DataFrame(rows)
        keys=['day','market','strategy']
        expected=o.set_index(keys).loc[a.set_index(keys).index]
        for col in ['held','proposed','admitted','target','next_fill','cost']:
            np.testing.assert_allclose(a[col],expected[col],atol=1e-6,rtol=0)
        audit=pd.read_csv(RUN/'history_audit.csv')
        audit=audit[audit.strategy.isin(['Chosen','Amount4'])].set_index(keys)
        np.testing.assert_allclose(a.set_index(keys).loc[audit.index,'delta_usd'],audit.delta,atol=1e-6,rtol=0)
        paths=[OUT/'reconstructed.csv',OUT/'log_terms.csv']
        a.to_csv(paths[0],index=False)
        pd.DataFrame(terms).to_csv(paths[1],index=False)
        c.commit('manual',manifest('manual',paths),'交易逐筆驗算結束')
        print('checked',len(a),len(audit),len(terms))
if __name__=='__main__':run()
