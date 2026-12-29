"""One coordinator. Durable progress on work, never on inactivity."""
from checkpoint import Journal,save,digest,ROOT
from datetime import datetime,timezone
from pathlib import Path
import os,sys,time,subprocess,json,threading,contextlib,msvcrt
RUN=ROOT/'run'
OUT=ROOT/'results'
WORK=ROOT/'work'
OLD=ROOT.parent/'v1.9.5'
SRC=OLD/'results'
FROZEN=[ROOT/'RESEARCH_PLAN.md',ROOT/'RESUME.md',ROOT/'checkpoint.py',OLD/'verification.json',ROOT.parent/'v1.9.4/results/audit.json']
def now():return datetime.now(timezone.utc).isoformat()
def manifest(name,paths):
    file=RUN/(name+'_hashes.json')
    save(file,{p.relative_to(ROOT).as_posix():digest(p) for p in paths})
    return [file]
def checked():
    for path,names,n in [(FROZEN[-1],FROZEN[-1].parents[1],33),(FROZEN[-2],SRC,25)]:
        files=json.loads(path.read_text())
        assert len(files)==n
        for k,h in files.items(): assert digest(names/k)==h,k
def log(text):
    with (ROOT/'checkpoint.md').open('a',encoding='utf8') as f:
        f.write('\n- '+datetime.now().astimezone().isoformat(timespec='seconds')+'　'+text+'\n')
class Coordinator:
    def __init__(self,name):
        for p in (RUN,OUT,WORK,RUN/'batches'): p.mkdir(exist_ok=True)
        self.file=open(RUN/'lock','a+b')
        self.file.seek(0)
        msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
        checked()
        self.j=Journal(RUN,FROZEN)
        self.j.s['pid']=os.getpid()
        self.j.s['command']=sys.argv
        self.name=name
        self.lock=threading.Lock()
        self.stop=threading.Event()
        self.j.begin()
        self.start=self.j.s['active_s']
        self.t=now()
        self.progress=name
        self.cpu=time.process_time()
        self.mark=self.start
        self.pulse('begin')
        log('啟動 '+name+'，PID '+str(os.getpid())+'，命令 python '+' '.join(sys.argv))
        threading.Thread(target=self.monitor,daemon=True).start()
    def pulse(self,event,batch=None,paths=()):
        with self.lock:
            at=time.monotonic()
            cpu=time.process_time()
            if at-self.j.started>90 or (event=='heartbeat' and cpu-self.cpu<.05):
                self.j.started=at
            self.cpu=cpu
            for attempt in range(7):
                try:
                    self.j.record(self.progress,batch,paths,pause=event=='pause')
                    break
                except PermissionError:
                    if attempt==6:raise
                    time.sleep(.05*2**attempt)
            s=self.j.s
            with (RUN/'heartbeats.jsonl').open('a') as f:
                f.write(json.dumps([now(),os.getpid(),self.name,event,round(cpu,2),round(s['active_s'],3),len(s['done']),self.progress])+'\n')
            if s['active_s']-self.mark>=540:
                log(f"進度 {self.progress}，已驗收 {len(s['done'])} 批，程式累計 {s['active_s']:.0f} 秒。")
                self.mark=s['active_s']
    def monitor(self):
        while not self.stop.wait(28):
            if not self.stop.is_set():self.pulse('heartbeat')
    def has(self,k):return k in self.j.s['done']
    def commit(self,k,paths,step):
        self.progress=step
        self.pulse('commit',k,paths)
    def close(self,msg):
        self.stop.set()
        self.progress=msg
        self.pulse('pause')
        with (RUN/'sessions.jsonl').open('a') as f:
            f.write(json.dumps([self.name,self.t,now(),self.j.s['active_s']-self.start])+'\n')
        log(msg+f"。已驗收 {len(self.j.s['done'])} 批，程式累計 {self.j.s['active_s']:.1f} 秒。")
        self.file.close()
@contextlib.contextmanager
def stage(name,next_step):
    j=Coordinator(name)
    try:yield j
    except BaseException as e:
        j.close(f'中斷 {name} {e!r}')
        raise
    else:j.close(next_step)
def demo():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=WORK) as tmp:
        r=subprocess.run([sys.executable,'-c',"""from checkpoint import *
p=Path(__import__('sys').argv[1]); j=Journal(p,[])
j.begin(); f=p/'one'; f.write_text('1'); j.record('two','one',[f])
(p/'two.tmp').write_text('partial')
os._exit(17)""",tmp],cwd=ROOT)
        assert r.returncode==17
        p=Path(tmp);j=Journal(p,[])
        assert list(j.s['done'])==['one'] and j.s['next']=='two'
        j.begin();f=p/'two';f.write_text('2');j.record('end','two',[f],True)
        assert len(Journal(p,[]).s['done'])==2
if __name__=='__main__':
    with stage('初始化及強制中斷演練','重建前版及核對分歧') as c:
        if not c.has('setup'):
            demo()
            p=RUN/'setup.json'
            save(p,dict(start='2026-12-29T19:21:27+08:00',python=sys.version,prior_hashes=[33,25],exit_test=17,recovered=2))
            c.commit('setup',[p],'baseline')
            print(p.read_text())
