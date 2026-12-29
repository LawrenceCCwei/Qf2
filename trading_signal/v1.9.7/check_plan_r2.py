"""Read-only checks for the v1.9.7 R2 inputs. No fitting or strategy replay."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PINS = {
    "RESEARCH_PLAN.md": "a1f0003cf6bc5d2fab6d198ae29dcceabd145b870b765e0bb47a3960d4f13932",
    "scope.py": "04deaaaace4b82707612ca3d6b63e0319fd769d5dd76200c7d3dc4ed3046e109",
    "blocked_universe.csv": "31f2edbeb4f1776e91beec722bcb9f6319fe9b4056295919c41617b044d44e68",
}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def check_period(tag, events, expected):
    book = [r for r in rows(BASE / f"v1.9.5/results/{tag}_ledger.csv")
            if r["strategy"] == "Amount4"]
    days = {r["date"]: j for j, r in enumerate(book)}
    assert len(days) == len(book) and list(days) == sorted(days)
    audit = [r for r in rows(BASE / f"v1.9.6/run/{tag}_audit.csv")
             if r["strategy"] == "Amount4" and r["blocked"] == "True"]
    counts = Counter(r["date"] for r in audit)
    assert set(counts.values()) <= {1, 2}
    keys = set()
    for r in audit:
        day, market = r["date"], r["market"]
        key = tag, day, market
        assert key not in keys and market in {"NQ", "GC"}, key
        keys.add(key)
        assert r["alert"] == "True" and float(r["delta"]) > 0, key
        assert r["fill_date"] == book[days[day] + 1]["date"], key
        assert float(r["held"]) == float(book[days[day]]["position_" + market]), key
        room = int(r["K"]) - max(0, float(r["side"]) * int(r["held"]))
        assert room == int(r["extra"]) > 0, key
        for field, value in events[key].items():
            if field == "period":
                continue
            actual = str(counts[day]) if field == "same_day_blocks" else r[field]
            if field in {"target", "K", "side", "held"}:
                actual, value = float(actual), float(value)
            assert actual == value, (key, field, actual, value)
    assert keys == {k for k in events if k[0] == tag}
    # Scheduled windows only. The last close is a forced liquidation.
    full = [sum(days[r["date"]] + 1 + h < len(book) for r in audit) for h in (1, 3, 5)]
    terminal = [sum(days[r["date"]] + 1 + h == len(book) - 1 for r in audit) for h in (1, 3, 5)]
    result = (len(book), len(keys), len(counts), sum(r["next_eligible"] == "True" for r in audit),
              sum(n == 2 for n in counts.values()), sum(int(r["extra"]) == 1 for r in audit),
              full, terminal)
    assert result == expected, (tag, result, expected)
    print(tag, "days, blocks, dates, eligible, pairs, one_lot, full[1,3,5], terminal[1,3,5]", result)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so input checks are enabled")
    for file, digest in PINS.items():
        assert hashlib.sha256((HERE / file).read_bytes()).hexdigest() == digest, file
    source = list(rows(HERE / "blocked_universe.csv"))
    events = {(r["period"], r["date"], r["market"]): r for r in source}
    assert len(events) == len(source) == 253
    check_period("history", events, (1007, 137, 126, 134, 11, 69, [137, 137, 137], [0, 0, 0]))
    check_period("main", events, (731, 116, 112, 112, 4, 84, [116, 115, 114], [1, 0, 0]))
    data = list(rows(BASE / "v1.9.4/data/daily.csv"))
    for symbol, start in [("MNQ", "2019-05-03"), ("MGC", "2019-01-02")]:
        assert min(r["date"] for r in data if r["symbol"] == symbol and r["close"]) == start
    print("PASS v1.9.7 R2 input inventory only")


if __name__ == "__main__":
    main()
