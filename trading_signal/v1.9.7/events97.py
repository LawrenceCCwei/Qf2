from engine97 import *
def sign(x):return np.sign(x.where(x.abs()>1e-6,0)).where(x.notna())
def run():
    summary=[];flips=[];matrix=[];daily=[]
    for tag in TAGS:
        events=read(tag+'_events')
        e=events[events.market.isin(M)]
        b=read(tag+'_base').pivot(index='date',columns='strategy',values='net_pnl')
        net=(b.B1-b.Q)/1e4
        daily.append(pd.DataFrame(dict(period=tag,date=b.index,net=net,positive=net.clip(lower=0),negative=net.clip(upper=0))))
        for grp,g in [('all',e),('changed',e[e.changed]),('natural',e[e.status=='natural']),('joint',events[~events.market.isin(M)])]:
            for strict in [False,True]:
                for col in ['d1','d3','d5','natural','end','hold1','hold3','hold5']:
                    s=g[col]
                    terminal=g['terminal'+col[-1]] if col[-1].isdigit() else g.status.eq('terminal')
                    a=s.mask(terminal&strict).dropna()
                    avoid=(-a).clip(lower=0);miss=a.clip(lower=0)
                    summary.append(dict(period=tag,group=grp,exclude_terminal=strict,h=col,n=len(g),censored=s.isna().sum(),
                        terminal=terminal.sum(),valid=len(a),negative=(a< -1e-6).sum(),positive=(a>1e-6).sum(),zero=(abs(a)<=1e-6).sum(),
                        median=a.median(),avoided=avoid.sum(),missed=miss.sum(),net=a.sum(),
                        max_avoid_share=avoid.max()/avoid.sum() if avoid.sum() else np.nan,max_miss_share=miss.max()/miss.sum() if miss.sum() else np.nan))
                for first,last in [('d1','d5'),('d1','d3'),('d1','natural'),('d1','end'),('hold1','hold5')]:
                    a=sign(g[first]);b=sign(g[last])
                    if strict:
                        mask=g.terminal1|(g['terminal'+last[-1]] if last[-1].isdigit() else g.status.eq('terminal'))
                        b=b.mask(mask)
                    denom=(a.eq(-1)&b.notna()).sum();n=(a.eq(-1)&b.eq(1)).sum()
                    info=dict(period=tag,group=grp,exclude_terminal=strict,first=first,last=last)
                    flips.append(dict(**info,complete=(a.notna()&b.notna()).sum(),denom=denom,rebound=n,rate=n/denom if denom else np.nan,
                        reverse=(a.eq(1)&b.eq(-1)).sum()))
                    for i in [-1,0,1]:
                        for j in [-1,0,1]:matrix.append(dict(**info,start=i,finish=j,count=(a.eq(i)&b.eq(j)).sum()))
    dump('event_summary',summary);dump('flips',flips);dump('cross',matrix);dump('B1_minus_Q',pd.concat(daily))
    print(read('flips').query("group=='all' and not exclude_terminal and last=='d5'"))
    digest('A_done')
    log('A 兩段通過，事件分母、九格與策略分解見 results_r2/flips.csv、cross.csv、B1_minus_Q.csv。下一步 B。')
if __name__=='__main__':run()
