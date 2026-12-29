"""Final integrity check for this local delivery, including independent audits."""
from control import *
import pandas as pd
import re
def check():
    checked()
    j=Journal(RUN,FROZEN)
    assert len(j.s['done'])==1950 and j.s['status']=='paused'
    for p,h in json.loads((ROOT/'verification.json').read_text(encoding='utf8')).items():
        assert digest(ROOT/p)==h,p
    assert pd.read_csv(OUT/'fit_reconciliation.csv').verified.sum()==120000
    assert pd.read_csv(OUT/'event_reconciliation.csv').event_checks.sum()==428800
    a=pd.read_csv(OUT/'intervention_reconciliation.csv')
    assert len(a)==210 and a.first_target.count()==194
    dest=ROOT/'delivery.json'
    for name in ['README.md','RUNBOOK.md']:
        for link in re.findall(r'\]\(([^)]+)\)',(ROOT/name).read_text(encoding='utf8')):
            assert (ROOT/link).is_file() or ROOT/link==dest,link
    if not dest.exists():
        if sys.argv[1:]!=['--seal']:
            print('All prerequisites verified, report is not sealed')
            return
        start=datetime.fromisoformat('2026-12-29T19:21:27+08:00')
        end=datetime.now().astimezone()
        elapsed=int((end-start).total_seconds())
        assert elapsed>=7200
        log(f'21:19:44–{end:%H:%M:%S} {elapsed-7097} 秒，完成 RUNBOOK、報告、校驗清單及重讀。全程工作區間聯集 {elapsed} 秒，協調器 {j.s["active_s"]:.1f} 秒已含於其中。1950 批全部驗收，剩餘 0 秒。無待續批次，不提交或推送。')
        files=[*ROOT.glob('*.py'),*ROOT.glob('*.md'),*OUT.iterdir(),ROOT/'verification.json',*WORK.glob('*_check.log')]
        save(dest,dict(status='completed',start=start.isoformat(),end=end.isoformat(),active_union_s=elapsed,
            journal_s=j.s['active_s'],remaining_s=0,files={f.relative_to(ROOT).as_posix():digest(f) for f in files}))
    meta=json.loads(dest.read_text(encoding='utf8'))
    for p,h in meta['files'].items():assert digest(ROOT/p)==h,p
    print(meta['status'],meta['active_union_s'],len(meta['files']))
if __name__=='__main__':check()
