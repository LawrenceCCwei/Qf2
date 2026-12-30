"""Test-period sensitivity of the v1.8.8 ML strategy to its probability thresholds.

Adapted from the instructor script che-wei-chang_threshold_sweep.py.
Run from repo root: python trading_signal/v1.8.8/threshold_sweep.py
Reads the saved v1.8.8 results, refits nothing, and writes threshold_sweep.csv.
Sensitivity check only: do not use it to choose a threshold.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("trading_signal/v1.8.8").resolve()))
import signal_backtest as sb

data = sb.bt.prepare_data()
calendar, test = data["calendar"], data["test_idx"]
forecasts = pd.read_csv(sb.OUT / "forecasts.csv")
grid = pd.read_csv(sb.OUT / "threshold_grid.csv")
chosen = pd.read_csv(sb.OUT / "selection.csv").set_index("year").threshold

row = calendar.get_indexer(pd.to_datetime(forecasts.date))
col = forecasts.market.map({m: i for i, m in enumerate(sb.bt.MARKETS)}).to_numpy()
limit = np.zeros((len(calendar), 3), dtype=int)
prob = np.full((len(calendar), 3), np.nan)
limit[row, col] = np.sign(forecasts.base) * forecasts.K
prob[row, col] = forecasts.probability
years = calendar.year.to_numpy()


def policy(tau_2024, tau_2026):
    tau = {2024: tau_2024, 2025: chosen[2025], 2026: tau_2026}
    return lambda t, held: sb.gated_position(
        np.sign(limit[t]), abs(limit[t]), held, prob[t] >= tau[years[t]])


pairs = {(a, b): policy(a, b)
         for a in grid.threshold[grid.year == 2024] for b in grid.threshold[grid.year == 2026]}
# Include the published pair exactly, as a check against summary.csv.
pairs["published"] = policy(chosen[2024], chosen[2026])
table = sb.summary(sb.simulate(data, test, pairs, final=True))
published = pd.read_csv(sb.OUT / "summary.csv").set_index("strategy").loc["ML"]
np.testing.assert_allclose(table.loc["published", "net_sharpe"], published.net_sharpe)
table = table.drop(index="published")
table.index = pd.MultiIndex.from_tuples(table.index, names=["threshold_2024", "threshold_2026"])
assert len(table) == 81 and table.index.is_unique and chosen[2025] == 0
table.to_csv(sb.OUT / "threshold_sweep.csv", lineterminator="\n")
print(f"{len(table)} pairs, net Sharpe {table.net_sharpe.min():.2f} to {table.net_sharpe.max():.2f}")
print(table.net_sharpe.unstack().round(2))
