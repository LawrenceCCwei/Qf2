"""Single-writer checkpoint utility. No experiment is launched by this module."""
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
BUDGET = 7200

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

class Journal:
    """Use only in the coordinating process. Workers produce immutable files."""
    def __init__(self, folder, sources, seed=20261202):
        self.dir = Path(folder).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir/'state.json'
        inputs = {str(Path(p).resolve()): digest(Path(p)) for p in sources}
        if self.path.exists():
            s = json.loads(self.path.read_text(encoding='utf8'))
            if (s['inputs'],s['seed']) != (inputs,seed):
                raise ValueError('Input or seed mismatch. Keep this run isolated.')
            for k,entry in s['done'].items():
                for name,h in entry.items():
                    if digest(self.dir/name)!=h:
                        raise ValueError('Invalid batch '+k)
        else:
            s = dict(version='1.9.6',seed=seed,inputs=inputs,done={},active_s=0,
                     remaining_s=BUDGET,status='ready',next='baseline',updated=None)
            save(self.path,s)
        self.s = s
        self.started = None

    def begin(self):
        if self.started is not None:
            raise RuntimeError('Already timing a work interval')
        self.started = time.monotonic()

    def record(self, next_step, batch=None, outputs=(), pause=False, now=None):
        if self.started is None:
            raise RuntimeError('Call begin before work')
        t = time.monotonic() if now is None else now
        elapsed = t-self.started
        if not 0 <= elapsed <= 90:
            raise RuntimeError('Unverified gap: resume from last record')
        s = dict(self.s)
        if batch is not None:
            if batch in s['done'] or not outputs:
                raise ValueError('Duplicate batch or empty outputs')
            files = {}
            for p in outputs:
                file = Path(p).resolve()
                name = file.relative_to(self.dir).as_posix()
                if file==self.path or not file.stat().st_size:
                    raise ValueError('Invalid output')
                files[name] = digest(file)
            s['done'] = {**s['done'],batch:files}
        active = s['active_s']+elapsed
        s.update(active_s=active,remaining_s=max(0,BUDGET-active),next=next_step,
                 status='paused' if pause else 'running',updated=datetime.now(timezone.utc).isoformat())
        save(self.path,s)
        self.s = s
        self.started = None if pause else t

def self_test():
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        a = p/'input'
        a.write_text('A')
        b = p/'result'
        b.write_text('verified')
        j = Journal(p,[a])
        j.begin()
        j.record('B','A',[b],pause=True,now=j.started+30)
        j = Journal(p,[a])
        assert j.s['remaining_s']==7170 and j.s['next']=='B'
        j.begin()
        try: j.record('B','A',[b])
        except ValueError: pass
        else: raise AssertionError('Duplicate accepted')
        try: j.record('B',now=j.started+500)
        except RuntimeError: pass
        else: raise AssertionError('Gap counted')
        for f in [a,b]:
            orig=f.read_bytes()
            f.write_text('changed')
            try: Journal(p,[a])
            except ValueError: pass
            else: raise AssertionError('Change missed')
            f.write_bytes(orig)
        assert Journal(p,[a]).s['remaining_s']==7170
    print('PASS: resume, duplicate, gap, input and output checks. No research run started.')

if __name__=='__main__':
    self_test()
