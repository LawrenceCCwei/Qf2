"""Descriptive v1.8.8 diagnostics from the saved decision and trading ledgers.

Run after signal_backtest.py. This script does not fit models or select parameters.
"""
from pathlib import Path
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
CAPITAL = 1_000_000.0
MARKETS = ("NQ", "GC", "CL")
STRATEGIES = ("Q95", "Momentum63", "ML", "Fixed")


def es95_pct(returns):
    """Mean loss in exactly the worst 5% of the empirical return distribution."""
    x = np.sort(np.asarray(returns, dtype=float))
    tail = 0.05 * len(x)
    whole = int(np.floor(tail))
    weight = tail - whole
    return -100.0 * (x[:whole].sum() + weight * x[whole]) / tail


def bool_column(series):
    return series.astype(str).str.lower().eq("true")


def score_rows(frame, column, metric):
    if frame.empty:
        return np.nan
    p = frame[column].to_numpy(dtype=float)
    y = frame["label"].to_numpy(dtype=float)
    if metric == "brier":
        return float(np.mean((p - y) ** 2))
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.mean(-y * np.log(p) - (1 - y) * np.log(1 - p)))


def annual_tables(ledger):
    ledger = ledger.copy()
    ledger["year"] = ledger.date.astype(str).str[:4].astype(int)
    annual, markets = [], []
    for year in sorted(ledger.year.unique()):
        for strategy in STRATEGIES:
            g = ledger[(ledger.year == year) & (ledger.strategy == strategy)]
            r = g.net_pnl.to_numpy(dtype=float) / CAPITAL
            pos = g[[f"position_{m}" for m in MARKETS]]
            sd = np.std(r, ddof=1)
            annual.append(dict(
                year=year, strategy=strategy, test_days=len(g),
                net_return_pct=100 * r.sum(), es95_pct=es95_pct(r),
                estimated_risk_pct=100 * g.prior_cov_risk.mean(),
                net_sharpe=np.sqrt(252) * r.mean() / sd if sd > 0 else np.nan,
                cost_pct=100 * g.trading_cost.sum() / CAPITAL,
                flat_days=int(pos.eq(0).all(axis=1).sum()),
            ))
            for market in MARKETS:
                markets.append(dict(
                    year=year, strategy=strategy, market=market,
                    net_return_contribution_pp=100 * (
                        g[f"gross_pnl_{market}"] - g[f"cost_{market}"]
                    ).sum() / CAPITAL,
                    held_days=int(g[f"position_{market}"].ne(0).sum()),
                ))
    return pd.DataFrame(annual), pd.DataFrame(markets)


def opportunity_table(decisions):
    q95 = decisions[decisions.strategy.eq("Q95")].copy()
    q95 = q95[bool_column(q95.eligible) & ~bool_column(q95.liquidation)].copy()
    aligned = np.maximum(0, np.sign(q95.proposed) * q95.held)
    q95 = q95[q95.K > aligned].copy()
    q95["year"] = q95.date.astype(str).str[:4].astype(int)
    q95["ml_pass_bool"] = bool_column(q95.ml_pass)
    q95["momentum_pass_bool"] = bool_column(q95.momentum_pass)
    rows = []
    years = sorted(decisions.date.astype(str).str[:4].astype(int).unique())
    for year in years:
        for market in MARKETS:
            g = q95[(q95.year == year) & (q95.market == market)]
            scored = g.dropna(subset=["label", "raw_probability", "probability"])
            allowed = scored[scored.ml_pass_bool]
            blocked = scored[~scored.ml_pass_bool]
            rows.append(dict(
                year=year, market=market, opportunities=len(g),
                ml_pass=int(g.ml_pass_bool.sum()),
                momentum_pass=int(g.momentum_pass_bool.sum()),
                scored_labels=len(scored),
                ml_pass_scored=len(allowed), ml_block_scored=len(blocked),
                ml_pass_win_rate_pct=100 * allowed.label.mean() if len(allowed) else np.nan,
                ml_block_win_rate_pct=100 * blocked.label.mean() if len(blocked) else np.nan,
                raw_brier=score_rows(scored, "raw_probability", "brier"),
                calibrated_brier=score_rows(scored, "probability", "brier"),
                raw_log_loss=score_rows(scored, "raw_probability", "log"),
                calibrated_log_loss=score_rows(scored, "probability", "log"),
                calibrated_mean_pct=100 * scored.probability.mean() if len(scored) else np.nan,
                calibrated_sd_pp=100 * scored.probability.std(ddof=1) if len(scored) > 1 else np.nan,
            ))
    return pd.DataFrame(rows)


def main():
    ledger = pd.read_csv(RESULTS / "ledger.csv")
    decisions = pd.read_csv(RESULTS / "decisions.csv")
    assert len(ledger) == 2924 and len(decisions) == 8760
    annual, markets = annual_tables(ledger)
    opportunities = opportunity_table(decisions)
    for year in annual.year.unique():
        p = markets[markets.year.eq(year)].groupby("strategy").net_return_contribution_pp.sum()
        a = annual[annual.year.eq(year)].set_index("strategy").net_return_pct
        np.testing.assert_allclose(p.reindex(a.index), a, atol=1e-8)
    annual.to_csv(RESULTS / "annual_diagnostics.csv", index=False, float_format="%.6f", lineterminator="\n")
    markets.to_csv(RESULTS / "market_contributions.csv", index=False, float_format="%.6f", lineterminator="\n")
    opportunities.to_csv(RESULTS / "entry_opportunities.csv", index=False, float_format="%.6f", lineterminator="\n")


if __name__ == "__main__":
    main()
