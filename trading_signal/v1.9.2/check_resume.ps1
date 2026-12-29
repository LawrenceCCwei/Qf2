# Run from the project root using the existing virtual environment.
$ErrorActionPreference='Stop'
@'
import sys,json
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd,numpy as np
sys.path.insert(0,'trading_signal/v1.9.2')
from inputs import ROOT,SEED,bt
from refit import batch
from threadpoolctl import threadpool_limits
from hashlib import sha256
rows=[]
with threadpool_limits(limits=1):
 d=bt.prepare_data()
 for group,n in [('refits',5000),('labels',3000)]:
  for block in [20,40]:
   for tag in ['main','history']:
    path=ROOT/'work'/group/f'{tag}_{block}.csv'
    with TemporaryDirectory(dir=ROOT/'work') as tmp:
     replay=Path(tmp)/path.name
     raw=path.read_bytes()
     replay.write_bytes(b''.join(raw.splitlines(keepends=True)[:-20]))
     batch(d,tag,SEED,n,block,Path(tmp),group=='labels')
     origin=pd.read_csv(path)
     regenerated=pd.read_csv(replay)
     assert len(regenerated)==len(origin)==n+1
     pd.testing.assert_frame_equal(origin,regenerated,rtol=0,atol=1e-12)
     info=dict(group=group,tag=tag,block=block,first=n-19,last=n,equal_bytes=raw==replay.read_bytes(),original_sha256=sha256(raw).hexdigest(),max_numeric_diff=float((origin.select_dtypes('number')-regenerated.select_dtypes('number')).abs().max().max()))
     print(info,flush=True)
     rows.append(info)
(ROOT/'refit_replay_check.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
'@ | & './nq_daily_ml/.venv/Scripts/python.exe' -
if ($LASTEXITCODE -ne 0) { throw 'Refit replay comparison failed' }
