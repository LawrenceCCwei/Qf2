from stage_d import *
def inference():
    effects=[];samples=[];sens=[]
    for tag in TAGS:
        b=read(tag+'_ledger')
        metrics=read(tag+'_metrics')
        excluded=read(tag+'_exclude')
        for mode in ['fixed','matched']:
            h=b[b['mode']==mode].pivot(index='date',columns='strategy',values='net_pnl')[NAMES]
            pnl=h.values.T/1e4
            n=len(h)
            for case in ['5bps','10bps','1pct']:
                table=metrics[(metrics['mode']==mode)&(metrics.case==case)].set_index('strategy')
                for pair in PAIRS:
                    fields={field:change(table[field],pair) for field in ['net','risk','cost','es','sr','mdd','turnover_pct']}
                    passed=fields['es']<0 and fields['sr']>=0
                    effects.append(dict(period=tag,mode=mode,case=case,pair=pair,**fields,
                      matched=abs(fields['risk'])<=.25 if pair!='interaction' else np.nan,direction=passed))
                    if case=='5bps':
                        for exc,df in excluded[excluded['mode']==mode].groupby('exclude'):
                            v=df.set_index('strategy')
                            d={f:change(v[f],pair) for f in ['net','es','sr']}
                            sens.append(dict(period=tag,mode=mode,pair=pair,exclude=exc,**d,
                                **{f+'_flip':np.sign(d[f])!=np.sign(fields[f]) for f in d}))
            for length in [20,40]:
                rng=np.random.default_rng(20261202)
                chunks=[]
                for j in range(100):
                    ids=(rng.integers(n,size=(100,(n+length-1)//length,1))+np.arange(length)).reshape(100,-1)[:,:n]%n
                    a=pnl[:,ids]
                    chunks.append(np.stack([tail(a),sharpe(a)]))
                result=np.concatenate(chunks,axis=-1)
                assert result.shape==(2,len(NAMES),10000)
                for metric,arr in zip(['es','sr'],result):
                    for pair in PAIRS:
                        data=change(dict(zip(NAMES,arr)),pair)
                        valid=data[np.isfinite(data)]
                        lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
                        samples.append(dict(period=tag,mode=mode,block=length,pair=pair,metric=metric,
                          lo=lo,hi=hi,cross=lo<=0<=hi,invalid=10000-len(valid)))
                print(tag,mode,length,flush=True)
    dump('effects',effects);dump('intervals',samples);dump('sensitivity',sens)
    df=pd.DataFrame(effects);ci=pd.DataFrame(samples)
    status=[]
    for pair in PAIRS[:-1]:
        a=df[df.pair==pair]
        for tag in TAGS:
            g=a[a.period==tag]
            r=g[g['mode']=='matched'].set_index('case')
            x=r.loc['5bps']
            c=ci[(ci.period==tag)&(ci['mode']=='matched')&(ci.block==20)&(ci.pair==pair)].set_index('metric')
            flags={case:bool(r.loc[case,'direction']!=x.direction) for case in ['10bps','1pct']}
            ok=np.isfinite([x.es,x.sr,x.risk]).all()
            status.append(dict(pair=pair,period=tag,evaluable=ok,risk=x.risk,es=x.es,sr=x.sr,net=x.net,
                matched=x.matched,direction=x.direction,passed=bool(ok and x.direction and x.matched),
                es_lo=c.loc['es','lo'],es_hi=c.loc['es','hi'],sr_lo=c.loc['sr','lo'],sr_hi=c.loc['sr','hi'],
                interval_cross=c.cross.any(),fixed_change=bool(g[(g['mode']=='fixed')&(g.case=='5bps')].direction.item()!=x.direction),
                fee_change=flags['10bps'],volume_change=flags['1pct']))
    tab=pd.DataFrame(status)
    tab['both_pass']=tab.groupby('pair').passed.transform('all')
    dump('decision',tab)
    print(tab[tab.pair.isin(['C1-B1','B5-B1m','B1-V'])].round(5).to_string(index=False))
    digest('D')
    log('D 完成，results_r2/decision.csv、intervals.csv、effects.csv、sensitivity.csv。共 '+str(len(samples))+' 個區間，無效抽樣 '+str(ci.invalid.sum())+'。')
if __name__=='__main__':inference()
