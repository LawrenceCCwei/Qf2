"""Estimate exploratory maximum-drawdown differences from the v1.9 ledger."""

import csv
import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT / "course_results_v1.9"
OUTPUT = PROJECT / "course_results_v1.10" / "drawdown_inference.csv"
STRATEGIES = ("EWMA", "MLP", "Extra Trees")
BLOCK_LENGTHS = (20, 10, 40)
ALPHA = 0.05


def drawdown_magnitude(daily_pnl, capital):
    """Calculate peak-to-trough drawdown, including the initial cash balance."""
    equity = np.cumsum(daily_pnl, axis=-2) + capital
    initial_cash = np.full_like(equity[..., :1, :], capital)
    equity = np.concatenate((initial_cash, equity), axis=-2)
    peaks = np.maximum.accumulate(equity, axis=-2)
    return np.max(1 - equity / peaks, axis=-2)


def load_ledger(config):
    with (SOURCE / "daily_net_pnl.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    dates = [row["date"] for row in rows]
    pnl = np.array([[float(row[name]) for name in STRATEGIES] for row in rows])

    if dates != sorted(set(dates)):
        raise ValueError("Ledger dates must be unique and in chronological order.")
    if (dates[0], dates[-1]) != (config["first_score_date"], config["last_score_date"]):
        raise ValueError("Ledger dates differ from the v1.9 run configuration.")
    if not np.isfinite(pnl).all():
        raise ValueError("Expected finite daily net P&L for all strategies.")
    return pnl


def check_reported_drawdowns(observed, days):
    with (SOURCE / "metrics.csv").open(newline="", encoding="utf-8") as file:
        metrics = {row[""]: row for row in csv.DictReader(file)}
    if any(int(float(metrics[name]["dates"])) != days for name in STRATEGIES):
        raise ValueError("Ledger row count differs from the v1.9 metrics.")
    expected = [-float(metrics[name]["drawdown"]) for name in STRATEGIES]
    np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)


def paired_drawdown_gaps(pnl, capital, block, draws, seed):
    days = len(pnl)
    rng = np.random.default_rng(seed)
    starts = rng.integers(
        0, days - block + 1, size=(draws, (days + block - 1) // block, 1)
    )
    indices = (starts + np.arange(block)).reshape(draws, -1)[:, :days]
    gaps = np.empty((draws, len(STRATEGIES) - 1))
    for first in range(0, draws, 250):
        batch = indices[first:first + 250]
        drawdowns = drawdown_magnitude(pnl[batch], capital)
        gaps[first:first + len(batch)] = drawdowns[:, :1] - drawdowns[:, 1:]
    return gaps


def main():
    config = json.loads((SOURCE / "run_config.json").read_text(encoding="utf-8"))
    capital = config["capital"]
    draws = config["bootstrap_draws"]
    seed = config["seed"]
    pnl = load_ledger(config)
    observed = drawdown_magnitude(pnl, capital)
    check_reported_drawdowns(observed, len(pnl))

    comparisons = len(STRATEGIES) - 1
    tail = ALPHA / (2 * comparisons)
    rows = []
    for block in BLOCK_LENGTHS:
        gaps = paired_drawdown_gaps(pnl, capital, block, draws, seed)
        lower, upper = np.quantile(gaps, [tail, 1 - tail], axis=0)
        for i, model in enumerate(STRATEGIES[1:]):
            rows.append(dict(
                model=model,
                benchmark=STRATEGIES[0],
                block_sessions=block,
                draws=draws,
                seed=seed,
                scoring_dates=len(pnl),
                model_drawdown_pct=round(100 * observed[i + 1], 6),
                benchmark_drawdown_pct=round(100 * observed[0], 6),
                drawdown_reduction_pp=round(100 * (observed[0] - observed[i + 1]), 6),
                adjusted_lower_pp=round(100 * lower[i], 6),
                adjusted_upper_pp=round(100 * upper[i], 6),
            ))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
