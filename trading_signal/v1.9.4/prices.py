"""Fetch the vendor's daily continuous series. Never fill a missing MCL with CL."""
from pathlib import Path
import hashlib,json,subprocess
import pandas as pd
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'

def fetch():
    DATA.mkdir(exist_ok=True)
    frames=[]
    logs=[]
    for symbol in ['MNQ','MGC','MCL']:
        url=f'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}%3DF?period1=1546300800&period2=1795737600&interval=1d'
        file=DATA/(symbol+'.json')
        if not file.exists():
            raw=subprocess.check_output(['curl.exe','-fsSL','--retry','2','--max-time','45','-A','Mozilla/5.0',url])
            assert json.loads(raw)['chart']['result']
            file.write_bytes(raw)
        r=json.loads(file.read_bytes())['chart']['result'][0]
        assert r['meta']['symbol']==symbol+'=F' and r['meta']['currency']=='USD'
        idx=pd.to_datetime(r.get('timestamp',[]),unit='s',utc=True).strftime('%Y-%m-%d')
        f=pd.DataFrame(r['indicators']['quote'][0],index=idx)
        if len(f):
            assert f.index.is_unique and f.index.is_monotonic_increasing
            f=f[(f.index<='2026-11-25')&f.close.notna()]
            frames.append(f.assign(symbol=symbol,date=f.index))
        logs.append(dict(symbol=symbol,url=url,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    observations=len(f),first=f.index.min() if len(f) else '',last=f.index.max() if len(f) else '',
                    no_volume=(f.volume.fillna(0)<=0).sum() if len(f) else 0))
    print(pd.DataFrame(logs).drop(columns=['url','sha256']))
    pd.DataFrame(logs).to_csv(DATA/'sources.csv',index=False)
    pd.concat(frames).to_csv(DATA/'daily.csv',index=False)

if __name__=='__main__': fetch()
