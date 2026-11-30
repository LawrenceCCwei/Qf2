"""Download four years of daily market data for NQ research.

Run: python download.py
Yahoo Finance's chart endpoint is an unofficial public source. Keep its raw
responses and do not infer contract roll rules from its continuous series.
"""

import csv
import hashlib
import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import requests


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
DAILY = ROOT / "data" / "daily"
SYMBOLS = {
    "NQ_F": "NQ=F",       # E-mini Nasdaq-100 futures, Yahoo continuous series
    "GC_F": "GC=F",       # COMEX gold futures, Yahoo continuous series
    "CL_F": "CL=F",       # NYMEX WTI crude oil futures, Yahoo continuous series
    "ES_F": "ES=F",       # E-mini S&P 500 futures
    "VIX": "^VIX",       # Cboe volatility index
    "QQQ": "QQQ",         # Nasdaq-100 ETF
    "TNX": "^TNX",       # 10-year Treasury yield index
    "DXY": "DX-Y.NYB",    # US Dollar Index
}
FIELDS = ["date", "open", "high", "low", "close", "adjclose", "volume"]


def fetch(symbol, start, end_exclusive):
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}"
    params = {
        "period1": int(datetime.combine(start, time.min, timezone.utc).timestamp()),
        "period2": int(datetime.combine(end_exclusive, time.min, timezone.utc).timestamp()),
        "interval": "1d",
        "events": "history",
    }
    response = requests.get(
        url,
        params=params,
        headers={"User-Agent": "Mozilla/5.0 (compatible; daily-research/1.0)"},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("chart", {}).get("error"):
        raise ValueError(payload["chart"]["error"])
    result = payload["chart"]["result"][0]
    return payload, result, response.url


def normalize(result, start, last_complete):
    timestamps = result.get("timestamp", [])
    quotes = result["indicators"]["quote"][0]
    adjusted = result["indicators"].get("adjclose", [{}])[0].get("adjclose", [])
    tz = ZoneInfo(result["meta"].get("exchangeTimezoneName", "America/New_York"))
    rows = []
    for i, stamp in enumerate(timestamps):
        day = datetime.fromtimestamp(stamp, tz).date()
        if not (start <= day <= last_complete):
            continue
        row = {"date": day.isoformat()}
        for field in ("open", "high", "low", "close", "volume"):
            row[field] = quotes.get(field, [None] * len(timestamps))[i]
        row["adjclose"] = adjusted[i] if i < len(adjusted) else None
        if row["close"] is not None:
            rows.append(row)
    rows.sort(key=lambda row: row["date"])
    dates = [row["date"] for row in rows]
    if len(dates) != len(set(dates)):
        raise ValueError("Duplicate session dates in Yahoo response")
    return rows


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    DAILY.mkdir(parents=True, exist_ok=True)
    exchange_today = datetime.now(ZoneInfo("America/New_York")).date()
    last_complete = exchange_today - timedelta(days=1)
    start = date(exchange_today.year - 4, exchange_today.month, exchange_today.day)
    end_exclusive = exchange_today + timedelta(days=1)
    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_start": start.isoformat(),
        "last_complete_date_cutoff": last_complete.isoformat(),
        "source": "Yahoo Finance chart API (unofficial)",
        "series": {},
    }
    for name, symbol in SYMBOLS.items():
        try:
            payload, result, url = fetch(symbol, start, end_exclusive)
            rows = normalize(result, start, last_complete)
            if not rows:
                raise ValueError("No complete daily bars returned")
            raw_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            (RAW / f"{name}.json").write_bytes(raw_bytes)
            with (DAILY / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            manifest["series"][name] = {
                "symbol": symbol,
                "status": "ok",
                "rows": len(rows),
                "first_date": rows[0]["date"],
                "last_date": rows[-1]["date"],
                "missing_volume_rows": sum(r["volume"] is None for r in rows),
                "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "url": url,
                "exchange_timezone": result["meta"].get("exchangeTimezoneName"),
            }
            print(f"{name}: {len(rows)} rows, {rows[0]['date']} to {rows[-1]['date']}")
        except Exception as exc:
            manifest["series"][name] = {"symbol": symbol, "status": "error", "error": str(exc)}
            print(f"{name}: ERROR {exc}")
    (ROOT / "data" / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if manifest["series"]["NQ_F"]["status"] != "ok":
        raise SystemExit("Primary NQ series download failed")


if __name__ == "__main__":
    main()
