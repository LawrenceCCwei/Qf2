"""Validate the published subset without local market snapshots or batch journals."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def check(folder, manifest, omitted=()):
    verified = 0
    for name, expected in manifest.items():
        if name in omitted:
            continue
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(path)
        verified += 1
    print(folder.relative_to(ROOT), verified, "hashes matched")

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))

def main():
    a,b,c,d,e = [ROOT / f"v1.9.{i}" for i in range(2,7)]
    check(a/"results", read(a/"results/verification.json")["sha256"])
    check(b/"results", read(b/"results/published.json"))
    if not rows(b/"results/checks.csv"):
        raise ValueError("No v1.9.3 checks")
    raw = read(c/"results/audit.json")
    check(c, raw, {p for p in raw if p.startswith("data/") and p!="data/sources.csv"})
    check(d/"results", read(d/"verification.json"))
    check(e, read(e/"verification.json"), {"run/state.json","run/sessions.jsonl","run/heartbeats.jsonl"})
    delivery = read(e/"delivery.json")["files"]
    # 64d75fc removed the pre-publication status note. Pin both known texts.
    original = "01275f59719a11e51a31dc5119ff8c753c95c92bc6e1ada0ffb13fe00f3530a6"
    published = "c1620c04a8472e65e400fcfa09bc0f470fc93079864ea1578d5b7811d11f0ca2"
    if delivery["README.md"] != original:
        raise ValueError("Unexpected v1.9.6 delivery manifest for README.md")
    if hashlib.sha256((e/"README.md").read_bytes()).hexdigest() == published:
        delivery["README.md"] = published
    check(e, delivery, {"checkpoint.md","work/event_check.log","work/fit_check.log","work/intervention_check.log"})
    for tag in ("history","main"):
        x = [r for r in rows(e/"results/daily_effects.csv") if r["period"]==tag]
        y = next(r for r in rows(e/"results/stress_delta.csv") if r["period"]==tag and r["scenario"]=="5bps")
        for col,ref in [("net_pnl_pp","net"),("es_delta_pp","es"),("trading_cost_pp","cost")]:
            if not math.isclose(sum(float(r[col]) for r in x),float(y[ref]),abs_tol=1e-9):
                raise ValueError((tag,col))
    print("Published daily attribution reconciles. Raw market data and local runs excluded.")

if __name__=="__main__":
    main()
