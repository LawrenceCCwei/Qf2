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
        if name == "README.md" and folder.parent == ROOT:
            revised = read(ROOT/"report_hashes.json")[folder.name]
            if expected != revised["before"]:
                raise ValueError("Unexpected source report hash for " + folder.name)
            expected = revised["after"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(path)
        verified += 1
    print(folder.relative_to(ROOT), verified, "hashes matched")

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))

def verify_recent():
    f, g, h, latest = [ROOT / version for version in ("v1.9.7", "v1.9.8", "v1.9.9", "v1.10.0")]
    check(f, read(f/"verification.json"))
    check(g, read(g/"audit.json"))
    check(g/"results", read(g/"verification.json"))
    check(h, read(h/"published.json"))
    manifest = read(latest/"delivery.json")
    files = {key: value for key, value in manifest["files"].items() if not key.startswith("run/")}
    # The published runbook redirects the local process log to the reproduction notes.
    book = (latest/"RUNBOOK.md").read_bytes()
    original = book.replace(b"(../../docs/reproduce.md#v1100)", b"(run/progress.jsonl)")
    if hashlib.sha256(original).hexdigest() != files.pop("RUNBOOK.md"):
        raise ValueError("Unexpected runbook change")
    check(latest, files)
    data = latest/"results"
    draws = rows(data/"target_draws.csv")
    if len(draws)*2 != manifest["replayed"] or len(rows(data/"reconciliation.csv"))*2 != manifest["independent_paths"]:
        raise ValueError("Replay counts differ from delivery")
    for period in ("history", "main"):
        sample = [x for x in draws if x["period"] == period]
        if [int(x["draw"]) for x in sample] != list(range(1, 6201)):
            raise ValueError((period, "draw IDs"))
        for col in ("es", "sr", "risk", "net", "es10", "sr10"):
            for x in sample:
                if not math.isclose(float(x[col]), float(x["B1_"+col])-float(x["V_"+col]), abs_tol=1e-9):
                    raise ValueError((period, x["draw"], col))
        metrics = {x["strategy"]: x for x in rows(data/f"{period}_metrics.csv")
                   if x["mode"] == "dynamic" and x["case"] == "5bps"}
        effect, = [x for x in rows(data/"effects.csv") if x["period"] == period
                   and x["mode"] == "dynamic" and x["case"] == "5bps" and x["pair"] == "B1-V"]
        for col in ("es", "sr", "risk", "net", "cost", "mdd"):
            delta = float(metrics["B1"][col]) - float(metrics["V"][col])
            if not math.isclose(delta, float(effect[col]), abs_tol=1e-9):
                raise ValueError((period, col))
    print("v1.10.0 replay counts, 12,400 paired draws and dynamic B1-V results verified.")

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
    delivery["README.md"] = published
    check(e, delivery, {"checkpoint.md","work/event_check.log","work/fit_check.log","work/intervention_check.log"})
    for tag in ("history","main"):
        x = [r for r in rows(e/"results/daily_effects.csv") if r["period"]==tag]
        y = next(r for r in rows(e/"results/stress_delta.csv") if r["period"]==tag and r["scenario"]=="5bps")
        for col,ref in [("net_pnl_pp","net"),("es_delta_pp","es"),("trading_cost_pp","cost")]:
            if not math.isclose(sum(float(r[col]) for r in x),float(y[ref]),abs_tol=1e-9):
                raise ValueError((tag,col))
    for version, report in read(ROOT/"report_hashes.json").items():
        if hashlib.sha256((ROOT/version/"README.md").read_bytes()).hexdigest() != report["after"]:
            raise ValueError(version + " reader documentation")
    verify_recent()
    print("Published daily attribution reconciles. Raw market data and local runs excluded.")

if __name__=="__main__":
    main()
