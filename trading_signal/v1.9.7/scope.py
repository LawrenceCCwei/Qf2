"""Read-only planning inventory. No outcome selection or alternative trading paths."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
inputs = ROOT.parent / "v1.9.6" / "run"
frames = []
for tag in ("history", "main"):
    audit = pd.read_csv(inputs / f"{tag}_audit.csv")
    events = audit.loc[(audit.strategy == "Amount4") & audit.blocked &
                       audit.market.isin(["NQ", "GC"])].copy()
    assert events.alert.all() and events.delta.gt(0).all()
    assert not events.duplicated(["date", "market"]).any()
    events["period"] = tag
    events["same_day_blocks"] = events.groupby("date").market.transform("size")
    frames.append(events[["period", "date", "market", "side", "held", "K", "target",
                          "fill_date", "next_eligible", "liquidation", "same_day_blocks"]])
all_events = pd.concat(frames, ignore_index=True).sort_values(["date", "market"])
all_events.to_csv(ROOT / "blocked_universe.csv", index=False)
print(all_events.groupby("period").agg(decisions=("date","size"), dates=("date","nunique"),
                                       next_eligible=("next_eligible","sum")))
