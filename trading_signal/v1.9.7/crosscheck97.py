"""Additional audit using the old engine and direct sums of archived records."""
from engine97 import *
def run():
    verify=[];errors=[]
    for tag in TAGS:
        c=load(tag);idx=c['ids']['test'];g=c['g']
        engine=old.engine(c['real'],np.column_stack([c['x'][:,:2],np.zeros(len(c['x']))]),g)
        flags=np.zeros_like(c['x'],dtype=bool)
        flags[g.day,g.i]=c['p']>=c['q']
        ref=read(tag+'_base').query("strategy=='B1'").reset_index(drop=True)
        events=read(tag+'_events')
        chosen=set()
        for name,part in events.groupby('market'):
            chosen.update([part.index[0],part.index[-1],part.end.abs().idxmax()])
        chosen.update(events.index[events.status!='natural'])
        chosen.update(events.index[(events.d1<0)&(events.d5>0)])
        for n in sorted(chosen):
            r=events.loc[n]
            engine.flags['Amount4']=flags.copy()
            for market in r.market.split('+'):
                i=M.index(market)
                assert flags[r.day,i]
                engine.flags['Amount4'][r.day,i]=False
            book=engine.run(idx,['Amount4'])
            delta=book.net_pnl.values-ref.net_pnl.values
            j=r.day-idx[0]
            assert abs(delta[:j+1]).max()<1e-6
            err=abs(delta.sum()-r.end)
            for h in [1,3,5]:
                if j+1+h<len(idx):
                    err=max(err,abs(delta[j+1:j+2+h].sum()-r['d'+str(h)]))
                else:assert pd.isna(r['d'+str(h)])
            assert err<1e-6
            verify.append(dict(period=tag,date=r.date,market=r.market,err=err))
        labels=read(tag+'_labels')
        for model in ['B1','B1m','B5','B1h']:
            raw=read(tag+'_scores_'+model)
            scores=raw.merge(labels,on=['day','market','part'],validate='1:1')
            assert scores.score.notna().equals(scores.usable_model)
            for m,frame in scores.groupby('market'):
                for row in frame[frame.score.notna()].itertuples():
                    hist=frame[(frame.day<row.day)&(frame.day>=row.day-252)].score.dropna()
                    if len(hist)<15:
                        hist=frame[frame.part=='match'].score.dropna() if row.part=='test' else pd.Series(dtype=float)
                    assert row.n==len(hist)
                    if row.n:assert abs(np.quantile(hist,.8)-row.cut)<1e-6
                    else:assert not row.alert and pd.isna(row.cut)
            test=scores[(scores.part=='test')&scores.common&scores.market.ne('CL')].copy()
            test['truth']=test[{'B1':'y1','B1m':'y1','B1h':'y1h','B5':'y5'}[model]]
            test['ae']=abs(test.score-test.truth)
            daily=test.groupby('date').ae.sum().nlargest(3)
            for rank,(date,ae) in enumerate(daily.items(),1):
                top=test[test.date==date].nlargest(1,'ae').iloc[0]
                errors.append(dict(period=tag,model=model,rank=rank,date=date,market=top.market,
                    prediction=top.score,truth=top.truth,daily_ae=ae,share=ae/test.ae.sum(),
                    mae_excluding_three=test.loc[~test.date.isin(daily.index),'ae'].mean()))
    dump('original_engine_check',verify);dump('forecast_outliers',errors)
    log(f'獨立抽查原引擎 {len(verify)} 條，最大淨差 USD {max(r["err"] for r in verify):.4g}，四組預測日與門檻通過。附加誤差集中度為事後描述。')
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
