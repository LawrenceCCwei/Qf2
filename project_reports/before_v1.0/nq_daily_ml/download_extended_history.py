"""Prepend available Yahoo daily history to the frozen 2010–2026 course dataset."""
import csv
import hashlib
import json
from datetime import date
from pathlib import Path

from download import FIELDS, fetch, normalize

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "data" / "course_history"
NEW = ROOT / "data" / "course_history_v1.9"
START = date(2000, 1, 1)
OVERLAP_END = date(2010, 1, 31)


def main():
    NEW.mkdir(exist_ok=True)
    original = json.loads((OLD / "manifest.json").read_text(encoding="utf-8"))
    manifest = {}
    for asset in ("NQ", "GC", "CL"):
        old_file = OLD / f"{asset}.csv"
        expected_hash = original[asset]["sha256"]
        assert hashlib.sha256(old_file.read_bytes()).hexdigest() == expected_hash
        with old_file.open(newline="", encoding="utf-8") as f:
            old_rows = list(csv.DictReader(f))
        raw, result, url = fetch(f"{asset}=F", START, date(2010, 2, 2))
        assert result["meta"]["dataGranularity"] == "1d"
        history = normalize(result, START, OVERLAP_END)
        first_frozen = old_rows[0]["date"]
        prefix = [r for r in history if r["date"] < first_frozen]
        assert len(prefix) >= 2200, f"{asset}: incomplete extended daily response"
        old_by_date = {r["date"]: float(r["close"]) for r in old_rows}
        overlap = [r for r in history if r["date"] in old_by_date]
        assert len(overlap) >= 10
        destination = NEW / f"{asset}.csv"
        rows = prefix + old_rows
        assert len({r["date"] for r in rows}) == len(rows)
        assert [r["date"] for r in rows] == sorted(r["date"] for r in rows)
        with destination.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        (NEW / f"{asset}_early_yahoo.json").write_text(json.dumps(raw), encoding="utf-8")
        manifest[asset] = {
            "ticker": f"{asset}=F", "first": rows[0]["date"], "last": rows[-1]["date"],
            "rows": len(rows), "snapshot_rows": len(old_rows), "historical_rows": len(prefix),
            "first_snapshot_date": first_frozen, "snapshot_sha256": expected_hash,
            "common_archive_dates": len(overlap), "archive_close_disagreements":
                sum(abs(r["close"] - old_by_date[r["date"]]) > 1e-6 for r in overlap),
            "early_archive_url": url,
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        }
        print(asset, manifest[asset])
    (NEW / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
