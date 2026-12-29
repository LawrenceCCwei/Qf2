"""Full research pipeline. Use a new batch directory to avoid stale draws."""
from pathlib import Path
import sys
import subprocess
import argparse
from inputs import ROOT,digest


def launch(task,*args):
    subprocess.run([sys.executable,str(ROOT/(task+'.py')),*map(str,args)],check=True)


def run(resume):
    if not resume and any(list((ROOT/'work'/k).glob('*.csv')) for k in ['refits','labels']):
        raise FileExistsError('Saved draws found. Use --resume only for identical code and inputs, or run in a clean copy.')
    launch('study')
    for n,extra in [(5000,[]),(3000,['--resample-label'])]:
        for block in [20,40]:
            launch('refit','--block',block,'--draws',n,*extra)
        launch('robustness','--draws',n,*extra)
    launch('verify','--all')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    run(parser.parse_args().resume)
