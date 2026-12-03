"""Exploratory position-sizing experiments for the Stage 2 whole-contract ledger."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_pinball_loss

import stage2_backtest as bt

POLICIES = {
    "original": (0.50, 1.50, 1),
    "tighter": (0.75, 1.25, 1),
    "smoother": (0.50, 1.50, 5),
    "tighter and smoother": (0.75, 1.25, 5),
}
MODELS = ("EWMA", "MLP", "EXTRA_TREES", "DOWNSIDE_Q95")
RISK_SCALES = np.arange(65, 151, 5) / 100
QUANTILE = 0.95


def market_covariance(data, markets):
    """Calculate the same aligned covariance using only traded markets."""
    active = [bt.MARKETS.index(market) for market in markets]
    covariance = np.full_like(data["cov"], np.nan)
    sigma = np.full_like(data["sigma"], 25.)
    changes = data["dollar_changes"][:, active]
    for t in range(59, len(changes)):
        window = changes[t - 59:t + 1]
        joined = window[np.isfinite(window).all(axis=1)]
        if len(joined) >= 45:
            covariance[t] = 0.
            submatrix = np.cov(joined, rowvar=False)
            covariance[t][np.ix_(active, active)] = submatrix
            sigma[t, active] = np.maximum(np.sqrt(np.diag(submatrix)), 25.)
    return dict(data, cov=covariance, sigma=sigma)


def downside_forecasts(data, year, markets, fold):
    """Predict loss quantiles against the existing trend direction."""
    calendar = data["calendar"]
    active = np.isin(bt.MARKETS, markets)
    direction = np.sign(data["trend252"])
    loss = np.full_like(direction, np.nan)
    loss[:-2] = (-direction[:-2] * bt.MULT * (data["close"][2:] - data["close"][1:-1])
                 / data["v20"][:-2])
    valid = data["label_ok"] & active & np.isfinite(loss) & (direction != 0)
    features = np.concatenate((data["features"], direction[..., None]), axis=2)
    outcome = calendar.to_series(index=np.arange(len(calendar))).shift(-2).to_numpy()

    def label_rows(start, end):
        return (valid & (calendar.to_numpy()[:, None] >= start.to_datetime64())
                & (outcome[:, None] <= end.to_datetime64()))

    train = label_rows(calendar[0], pd.Timestamp(year-4, 12, 31))
    validation = label_rows(pd.Timestamp(year-3, 1, 1), pd.Timestamp(year-3, 12, 31))
    calibration = label_rows(pd.Timestamp(year-2, 1, 1), pd.Timestamp(year-1, 12, 31))
    assert (train.sum(axis=0)[active] >= 1250).all() and validation.any()
    candidates = [
        HistGradientBoostingRegressor(loss="quantile", quantile=QUANTILE, max_iter=60,
            max_leaf_nodes=leaves, min_samples_leaf=80, l2_regularization=1.,
            early_stopping=False, random_state=bt.SEED).fit(features[train], loss[train])
        for leaves in (7, 15)
    ]
    def validation_loss(model):
        return mean_pinball_loss(loss[validation], model.predict(features[validation]), alpha=QUANTILE)
    model = min(candidates, key=validation_loss)

    def predict(dates):
        good = data["feature_ok"][dates] & active & np.isfinite(direction[dates]) & (direction[dates] != 0)
        raw = np.full(good.shape, np.nan)
        if good.any():
            raw[good] = model.predict(features[dates][good])
        return raw

    cal_dates, test_dates = fold["cal_dates"], fold["test_dates"]
    cal_raw, test_raw = predict(cal_dates), predict(test_dates)
    cal_weights, test_weights = np.ones_like(cal_raw), np.ones_like(test_raw)
    audit = []
    for i in np.flatnonzero(active):
        eligible = calibration[cal_dates, i] & np.isfinite(cal_raw[:, i])
        if eligible.sum() < 45:
            continue
        rows = cal_dates[eligible]
        offset = np.quantile(loss[rows, i] - cal_raw[eligible, i], QUANTILE)
        reference = max(1., np.quantile(loss[rows, i] * data["v20"][rows, i], QUANTILE))
        for dates, raw, weights in ((cal_dates, cal_raw, cal_weights), (test_dates, test_raw, test_weights)):
            forecast = (raw[:, i] + offset) * data["v20"][dates, i]
            usable = np.isfinite(forecast)
            weights[usable, i] = np.clip(np.sqrt(reference / np.maximum(forecast[usable], 1.)), .5, 1.5)
        test_mask = (valid[test_dates, i] & np.isfinite(test_raw[:, i])
                     & (outcome[test_dates] <= bt.TEST_END.to_datetime64()))
        realized = loss[test_dates[test_mask], i]
        forecast = test_raw[test_mask, i] + offset
        audit.append(dict(year=year, market=bt.MARKETS[i], leaves=model.max_leaf_nodes,
            validation_pinball=validation_loss(model), calibration_rows=len(rows), test_rows=len(realized),
            test_pinball=mean_pinball_loss(realized, forecast, alpha=QUANTILE),
            test_coverage=np.mean(realized <= forecast)))
    return cal_weights, test_weights, audit


def calibration_risk(data, dates, markets, variants, scales):
    """Batch the original order-admission rule over candidate calibration scales."""
    targets = np.asarray(variants)[:, None, :, :] * np.asarray(scales)[None, :, None, None]
    held = np.zeros(targets.shape[:2] + (3,), dtype=int)
    pending = held.copy()
    cumulative = np.zeros(targets.shape[:2])
    count = 0
    for j, t in enumerate(dates):
        eligible = data["eligible"][t]
        held = np.where(eligible, pending, held)
        cov = data["cov"][t-1]
        if np.isfinite(cov).all():
            variance = np.einsum("...i,ij,...j->...", held, cov, held)
            cumulative += np.sqrt(np.maximum(252 * variance, 0)) / bt.CAPITAL
            count += 1
        notional = bt.order_notional(data, t)
        pending = held.copy()
        if np.isfinite(notional).all():
            base = bt.base_position(data, t, markets=markets)[2]
            desired = np.trunc(base * targets[:, :, j, :])
            caps = np.floor(.75 * bt.CAPITAL / notional)
            admitted = np.sign(desired) * np.minimum(np.abs(desired), caps)
            gross = np.sum(np.abs(admitted) * notional, axis=-1, keepdims=True)
            ratio = np.minimum(1., 1.5 * bt.CAPITAL / np.maximum(gross, 1.))
            admitted = np.trunc(admitted * ratio).astype(int)
            pending = np.where(eligible, admitted, held)
    assert count > 0
    return cumulative / count


def es95(values, axis=-1):
    size = values.shape[axis]
    count = int(math.ceil((1 - QUANTILE) * size))
    worst = np.partition(np.moveaxis(values, axis, -1), count-1, axis=-1)[..., :count]
    return -100 * worst.mean(axis=-1)


def run_risk_experiments(data, yearly, *, no_gold_yearly=None):
    reports, inference_inputs, fold_rows, forecast_rows, alternative = [], [], [], [], []
    for markets in (bt.MARKETS, ("NQ", "CL")):
        universe = "/".join(markets)
        subset = data if markets == bt.MARKETS else market_covariance(data, markets)
        variants = [(policy, model) for policy in POLICIES for model in MODELS]
        labels = [f"{policy} | {model}" for policy, model in variants]
        multipliers = {label: np.ones_like(data["close"]) for label in labels}
        raw_two_market = {model: np.ones_like(data["close"]) for model in MODELS if model != "DOWNSIDE_Q95"}
        for year, original in yearly.items():
            if markets == bt.MARKETS:
                fold = original
            elif no_gold_yearly is not None:
                fold = no_gold_yearly[year]
            else:
                fold = bt.predictions_for_year(subset, year, markets)
            print(f"Risk diagnostics: {universe} {year}", flush=True)
            calibration, test = fold["cal_dates"], fold["test_dates"]
            qcal, qtest, audit = downside_forecasts(subset, year, markets, fold)
            forecast_rows.extend(dict(row, universe=universe) for row in audit)
            raw = {"EWMA": (fold["ewma_cal"], fold["ewma_test"]), "DOWNSIDE_Q95": (qcal, qtest)}
            raw.update({model: (item["cal_mult"], item["test_mult"]) for model, item in fold["models"].items()})
            for model in raw_two_market:
                raw_two_market[model][test] = raw[model][1]
            weights = []
            for policy, model in variants:
                lo, hi, span = POLICIES[policy]
                joined = np.clip(np.concatenate(raw[model]), lo, hi)
                weights.append(pd.DataFrame(joined).ewm(span=span, adjust=False).mean().to_numpy())
            calibration_sizes = np.asarray(weights)[:, :len(calibration), :]
            risks = calibration_risk(subset, calibration, markets, calibration_sizes, RISK_SCALES)
            reference = risks[0, np.flatnonzero(np.isclose(RISK_SCALES, 1.))[0]]
            for i, (policy, model) in enumerate(variants):
                best = min(range(len(RISK_SCALES)), key=lambda j: (round(abs(risks[i, j]-reference), 12), abs(RISK_SCALES[j]-1)))
                mult = RISK_SCALES[best]
                multipliers[labels[i]][test] = weights[i][len(calibration):] * mult
                fold_rows.append(dict(universe=universe, year=year, policy=policy, model=model, scale=mult,
                    cal_risk_pct=100*risks[i,best], cal_gap_vs_original_ewma_pp=100*(risks[i,best]-reference)))
        ledger = bt.simulate(subset, multipliers, markets=markets, strategies=labels)
        wide = ledger.pivot(index="date",columns="strategy",values="net_pnl") / bt.CAPITAL
        risk_by_fold = ledger.assign(year=ledger.date.str[:4].astype(int)).groupby(["strategy","year"]).prior_cov_risk.mean()
        for row in fold_rows:
            if row["universe"] == universe:
                row["test_risk_pct"] = 100*risk_by_fold[f'{row["policy"]} | {row["model"]}',row["year"]]
                row["test_gap_vs_same_policy_ewma_pp"] = row["test_risk_pct"] - 100*risk_by_fold[f'{row["policy"]} | EWMA',row["year"]]
        summary = bt.summarize(ledger).set_index("strategy")
        for i, (policy, model) in enumerate(variants):
            label = labels[i]
            stats = summary.loc[label]
            pnl = wide[label].to_numpy()
            reports.append(dict(universe=universe, policy=policy, model=model, net_sharpe=stats.net_sharpe,
                es95_pct=es95(pnl), max_drawdown_pct=100*stats.max_drawdown,
                annual_vol_pct=100*stats.annualized_volatility, cost_usd=stats.total_trading_cost,
                net_pnl_usd=stats.cumulative_net_pnl))
            if model != "EWMA":
                inference_inputs.append((universe, policy, model, pnl, wide[f"{policy} | EWMA"].to_numpy()))
        if markets != bt.MARKETS:
            assert (ledger.position_GC == 0).all()
            raw_two_market["C"] = np.ones_like(data["close"])
            without_gc = bt.simulate(subset, raw_two_market, markets=markets, strategies=("C", "EWMA", "MLP", "EXTRA_TREES"))
            assert (without_gc.position_GC == 0).all()
            alternative.append(bt.summarize(without_gc))
    return (pd.DataFrame(reports), pd.DataFrame(fold_rows), pd.DataFrame(forecast_rows),
            alternative[0], paired_es(inference_inputs))


def paired_es(pairs):
    """Bonferroni percentile intervals using shared circular blocks."""
    rng = np.random.default_rng(bt.SEED)
    n = len(pairs[0][3])
    block, draws = 20, 10_000
    starts = rng.integers(0, n, size=(draws, math.ceil(n / block)))
    tail = .05 / (2*len(pairs))
    report = []
    for universe, policy, model, treated, control in pairs:
        dist = []
        for batch in np.array_split(starts, math.ceil(draws / 32)):
            indices = ((batch[..., None] + np.arange(block)) % n).reshape(len(batch), -1)[:, :n]
            dist.extend(es95(treated[indices]) - es95(control[indices]))
        lo, hi = np.quantile(dist, [tail, 1-tail])
        report.append(dict(universe=universe, policy=policy, model=model,
            delta_es95_pp=es95(treated) - es95(control), adjusted_low_pp=lo, adjusted_high_pp=hi))
    return pd.DataFrame(report)
