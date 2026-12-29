"""Compare both coefficients on the identical resampled histories. Never select from test outcomes."""
from control import *
import numpy as np
import pandas as pd
def summarize(write=False):
    s=json.loads((RUN/'state.json').read_text(encoding='utf8'))
    frames=[]
    for start in range(1,10001,25):
        keys=[f'events_{b}_{start:05}' for b in [20,40]]
        if not all(k in s['done'] for k in keys):break
        for k in keys:
            record=s['done'][k]
            path=RUN/next(iter(record))
            assert digest(path)==next(iter(record.values()))
            frames.append(pd.read_csv(path))
    x=pd.concat(frames,ignore_index=True)
    n=len(frames)//2*25
    assert len(x)==128*n and not x.duplicated(['date','market','draw','block']).any()
    assert sorted(x.draw.unique())==list(range(1,n+1))
    x['equal_start_joint']=~x.held_diff&x.joint
    x['same_flag_diff_fill']=~x.flag_diff&x.next_fill_diff
    x['same_flag_but_held']=~x.flag_diff&x.held_diff
    x['any_alert']=x.flag_01|x.flag_10
    for suffix in ['01','10']:
        assert (x['flag_'+suffix]==(x['score_'+suffix]>=x['cut_'+suffix])).all()
        assert (x['after_'+suffix]==x['held_'+suffix]+x['next_fill_'+suffix]).all()
    fields='flag_01 flag_10 both any_alert flag_diff held_diff target_diff next_fill_diff after_diff same_direction joint equal_start_joint same_flag_diff_fill same_flag_but_held'.split()
    keys=['block','date','market','A']
    stats=x.groupby(keys)[fields].mean()
    assert len(stats)==128 and x.groupby(keys).size().eq(n).all()
    stats['n']=n
    for col in ['both','flag_diff','next_fill_diff','joint','same_direction']:
        stats[col+'_mcse']=np.sqrt(stats[col]*(1-stats[col])/n)
    stats=stats.reset_index()
    z=x[x.A].groupby(['block','draw'])[fields].sum()
    repeat=z.groupby(level=0).agg(['mean','std','median','min','max'])
    repeat.columns=['_'.join(a) for a in repeat.columns]
    repeat['n']=n
    for col in ['flag_diff','next_fill_diff','joint','same_direction']:
        repeat[col+'_mean_mcse']=repeat[col+'_std']/np.sqrt(n)
    print('balanced n',n)
    print(stats.loc[~stats.A,['block','date','both','flag_diff','next_fill_diff','after_diff','same_flag_diff_fill']].round(4).to_string(index=False))
    print(repeat[['same_direction_mean','joint_mean','equal_start_joint_mean']].round(3))
    if write:
        stats.to_csv(OUT/'event_stability.csv',index=False)
        repeat.to_csv(OUT/'event_counts.csv')
        z.to_csv(OUT/'event_draws.csv')
    return n
if __name__=='__main__':
    if '--save' in sys.argv:
        with stage('彙整平衡成交樣本','驗收全部批次') as c:
            if not c.has('event_summary'):
                n=summarize(True)
                c.commit('event_summary',manifest('event_summary',[OUT/(f+'.csv') for f in ['event_stability','event_counts','event_draws']]),str(n)+' 組配對彙整完成')
    else:summarize()
