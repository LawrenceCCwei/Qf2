"""Portfolio risk caps on the whole-contract Stage 2 execution ledger."""
from fractions import Fraction
import math

import numpy as np
import pandas as pd

import stage2_backtest as bt
from stage2_risk import es95


def estimated_risk(contracts, covariance):
    variance = np.einsum("...i,ij,...j->...", contracts, covariance, contracts)
    return np.sqrt(np.maximum(252 * variance, 0)) / bt.CAPITAL


def cap_target(target, eligible, covariance, cap):
    """Find the largest feasible proportional size on the integer sizing path."""
    initial = float(estimated_risk(target, covariance))
    if initial <= cap:
        return target, initial, initial

    qty = np.abs(target[eligible])
    signs = np.sign(target[eligible])
    # Each fraction is a breakpoint at which at least one whole-contract amount changes.
    fractions = {Fraction(0), Fraction(1)}
    for size in qty:
        fractions.update(Fraction(k, int(size)) for k in range(1, size))
    candidates = np.repeat(target[None, :], len(fractions), axis=0)
    candidates[:, eligible] = [
        signs * ((qty * f.numerator) // f.denominator)
        for f in sorted(fractions, reverse=True)
    ]
    risks = estimated_risk(candidates, covariance)
    feasible = np.flatnonzero(risks <= cap)
    chosen = feasible[0] if feasible.size else int(np.argmin(risks))
    return candidates[chosen], initial, float(risks[chosen])


def risk_cap_sweep(inputs, caps, forecast_names):
    """Compare fixed caps with the no-cap strategy using the same forecasts."""
    assert all(0 < cap < 1 for cap in caps) and len(caps) == len(set(caps))
    summary, comparisons, ledger_returns = [], [], {}
    pos_cols = [f"position_{market}" for market in bt.MARKETS]
    for markets, data, multipliers in inputs:
        universe = "/".join(markets)
        cases = {
            f"{name} | {label}": (name, cap)
            for name in forecast_names
            for label, cap in [("No cap", None), *((f"{cap:.1%}", cap) for cap in caps)]
        }
        weights = {key: multipliers[method] for key, (method, _) in cases.items()}
        adjustments = {key: [0, 0] for key in cases}

        def filter_positions(key, date_index, target, eligible, covariance):
            cap = cases[key][1]
            if cap is None or not np.isfinite(covariance).all():
                return target
            adjusted, before, after = cap_target(target, eligible, covariance, cap)
            adjustments[key][0] += int(not np.array_equal(adjusted, target))
            adjustments[key][1] += int(after > cap)
            return adjusted

        ledger = bt.simulate(data, weights, markets=markets, strategies=tuple(cases),
                             position_filter=filter_positions)
        expected_dates = len(data["test_idx"])
        assert ledger.groupby("strategy").size().eq(expected_dates).all()
        if "GC" not in markets:
            assert (ledger.position_GC == 0).all()
        stats = bt.summarize(ledger).set_index("strategy")
        for key, group in ledger.groupby("strategy", sort=False):
            method, cap = cases[key]
            values = group.net_pnl.to_numpy() / bt.CAPITAL
            ledger_returns[universe, key] = values
            row = stats.loc[key]
            cagr = (1 + row.cumulative_net_pnl / bt.CAPITAL) ** (252 / expected_dates) - 1
            max_drawdown = row.max_drawdown
            summary.append(dict(
                universe=universe, forecast=method, cap_pct=None if cap is None else 100*cap,
                es95_pct=es95(values), max_drawdown_pct=100*max_drawdown, net_sharpe=row.net_sharpe,
                calmar=cagr/max_drawdown if max_drawdown > 0 else np.nan,
                annual_vol_pct=100*row.annualized_volatility, net_pnl_usd=row.cumulative_net_pnl,
                cost_usd=row.total_trading_cost, flat_pct=100*group[pos_cols].eq(0).all(axis=1).mean(),
                average_prior_cov_risk_pct=100*group.prior_cov_risk.mean(),
                orders_reduced=adjustments[key][0], orders_unresolved=adjustments[key][1],
                held_breach_days=None if cap is None else int(group.prior_cov_risk.gt(cap + 1e-12).sum())))
            if cap is not None:
                comparisons.append((universe, method, cap, key, f"{method} | No cap"))
    return pd.DataFrame(summary), paired_cap_inference(ledger_returns, comparisons)


def sample_metrics(returns):
    equity = 1.0 + np.cumsum(returns, axis=-1)
    equity = np.concatenate((np.ones_like(equity[..., :1]), equity), axis=-1)
    mdd = 100 * np.max(1 - equity / np.maximum.accumulate(equity, axis=-1), axis=-1)
    std = returns.std(axis=-1, ddof=1)
    sharpe = np.divide(np.sqrt(252) * returns.mean(axis=-1), std,
                       out=np.full_like(std, np.nan), where=std > 0)
    return np.stack((es95(returns), mdd, sharpe), axis=-1)


def paired_cap_inference(ledger_returns, comparisons):
    """Compare each cap to its own no-cap control with common circular blocks."""
    size = len(next(iter(ledger_returns.values())))
    block, draws = 20, 10_000
    starts = np.random.default_rng(bt.SEED).integers(0, size,
        size=(draws, math.ceil(size / block)))
    indices = ((starts[..., None] + np.arange(block)) % size).reshape(draws, -1)[:, :size]
    batches = np.array_split(indices, math.ceil(draws / 32))
    bootstrap = {
        key: np.concatenate([sample_metrics(returns[batch]) for batch in batches])
        for key, returns in ledger_returns.items()
    }
    metrics = ("ES95 (pp)", "Maximum drawdown (pp)", "Net Sharpe")
    tail = .05 / (2 * len(comparisons) * len(metrics))
    rows = []
    for universe, method, cap, key, reference in comparisons:
        treated, control = (universe, key), (universe, reference)
        observed = sample_metrics(ledger_returns[treated]) - sample_metrics(ledger_returns[control])
        gaps = bootstrap[treated] - bootstrap[control]
        for i, metric in enumerate(metrics):
            valid = gaps[np.isfinite(gaps[:, i]), i]
            interval = np.quantile(valid, [tail, 1-tail]) if len(valid) else (np.nan, np.nan)
            rows.append(dict(universe=universe, forecast=method, cap_pct=100*cap, metric=metric,
                cap_minus_no_cap=observed[i], adjusted_low=interval[0], adjusted_high=interval[1],
                valid_bootstrap_draws=len(valid)))
    return pd.DataFrame(rows)
