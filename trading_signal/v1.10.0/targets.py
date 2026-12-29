"""Calibration-year uncertainty, separate from paired test-day inference."""
from core import *
import msvcrt,threading
BATCH=RUN/'batches'
def pulse(event,step):
    with (RUN/'progress.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(dict(time=now(),pid=os.getpid(),event=event,step=step,cpu=time.process_time()))+'\n')
def watch(stop,status):
    while not stop.wait(27):pulse('heartbeat',status[0])
def data(tag):
    c,a=context(tag)
    ref=read(tag+'_calibration_days')
    assert ref.date.tolist()==c['dd']['calendar'][c['ids']['match']].strftime('%Y-%m-%d').tolist()
    return Replay(c,'test',a),ref.prior_cov_risk.values*100
def perturb(risks,tag,num):
    rng=np.random.default_rng([20261202,TAGS.index(tag)+1,num])
    n=len(risks)
    idx=(rng.integers(n,size=((n+19)//20,1))+np.arange(20)).ravel()[:n]%n
    return risks[idx].mean()
def pair(s,risks,tag,num):
    goal=perturb(risks,tag,num) if num else risks.mean()
    frames=s.book(['B1','V'],'dynamic',dict(B1=goal,V=goal))
    row=dict(period=tag,draw=num,target=goal)
    books={}
    for name,book in frames.groupby('strategy'):
        pos=book[POS].values
        assert len(book)==len(s.idx) and not pos[-1].any() and not pos[0].any()
        gross=(pos[:-1]*s.dx).sum(1)
        costs=np.where(pos[1:]!=pos[:-1],abs(np.diff(pos,axis=0))*s.prices*.0005,0).sum(1)
        assert abs(gross-costs-book.net_pnl.values[1:]).max()<1e-6
        daily=book.net_pnl.values/10000
        double=daily-book.trading_cost.values/10000
        risk=book.prior_cov_risk.values*100
        books[name]=risk
        row.update({f'{name}_{k}':v for k,v in dict(risk=risk.mean(),mae=abs(risk-goal).mean(),
             es=tail(daily),sr=sharpe(daily),net=daily.sum(),es10=tail(double),sr10=sharpe(double)).items()})
        if not num:
            orig=read(tag+'_ledger')
            a=orig[(orig['mode']=='dynamic')&(orig.strategy==name)]
            np.testing.assert_array_equal(a[POS],pos)
            np.testing.assert_allclose(a.net_pnl,book.net_pnl,rtol=0,atol=1e-6)
    for k in ['risk','es','sr','net','es10','sr10']:row[k]=row['B1_'+k]-row['V_'+k]
    row['daily_gap']=abs(books['B1']-books['V']).mean()
    row['balanced']=abs(row['risk'])<=.25
    row['point']=row['balanced'] and row['es']<0 and row['sr']>=0
    row['robust']=row['point'] and row['es10']<0 and row['sr10']>=0
    return row
def audit(df,start):
    assert len(df)==20 and not df.duplicated(['period','draw']).any()
    assert np.isfinite(df.select_dtypes(include='number')).all().all()
    for tag in TAGS:assert df[df.period==tag].draw.tolist()==list(range(start,start+10))
def run(limit,deadline):
    check()
    assert limit%10==0 and 10<=limit<=10000
    freeze={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'targets.py',RUN/'inputs.json',*[OUT/(t+'_calibration_days.csv') for t in TAGS]]}
    manifest=RUN/'target_inputs.json'
    if manifest.exists():assert json.loads(manifest.read_text())==freeze
    else:manifest.write_text(json.dumps(freeze))
    setups={tag:data(tag) for tag in TAGS}
    for tag in TAGS:pair(*setups[tag],tag,0)
    starttime=time.monotonic()
    status=[0];stop=threading.Event()
    pulse('start',0)
    th=threading.Thread(target=watch,args=(stop,status),daemon=True)
    th.start()
    log(f'Target check started PID {os.getpid()} deadline {deadline}. Zero draw agrees.')
    try:
        lastlog=starttime
        for start in range(1,limit+1,10):
            path=BATCH/f'{start:05}.csv'
            chk=path.with_suffix('.sha256')
            if chk.exists():
                assert sha(path)==chk.read_text()
                status[0]=start+9
                continue
            if deadline and now()>=deadline:break
            rows=[]
            for num in range(start,start+10):
                for tag in TAGS:rows.append(pair(*setups[tag],tag,num))
                status[0]=num
            df=pd.DataFrame(rows)
            audit(df,start)
            tmp=path.with_suffix('.pending')
            df.to_csv(tmp,index=False)
            if path.exists():
                assert sha(path)==sha(tmp)
                tmp.unlink()
            else:os.replace(tmp,path)
            audit(pd.read_csv(path),start)
            chktmp=path.with_suffix('.tmp')
            chktmp.write_text(sha(path));os.replace(chktmp,chk)
            pulse('verified',start+9)
            if start==1 or time.monotonic()-lastlog>=480:
                log(f'Target draws through {start+9} per period, paired full paths, run/batches/{path.name}, PID {os.getpid()}.')
                lastlog=time.monotonic()
        log(f'Target replays finished at {status[0]} per period. Verify batch hashes and summarize.')
    except BaseException as exc:
        log(f'Interrupted {exc!r}. Recheck last complete pair before resume.')
        raise
    finally:
        stop.set();th.join()
        pulse('stop',status[0])
if __name__=='__main__':
    with (RUN/'writer.lock').open('a+b') as lock,threadpool_limits(limits=1):
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else None)
