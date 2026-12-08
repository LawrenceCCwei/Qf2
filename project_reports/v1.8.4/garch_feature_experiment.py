"""Isolate one extra GARCH volatility feature in the signed-loss Q95 tree."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import mean_pinball_loss
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parent
BASE_RESULTS = PROJECT.parent / "v1.8.3" / "results"
sys.path.insert(0, str(PROJECT.parent / "v1.8"))
import garch_q95_experiment as garch

prior = garch.prior
bt = prior.bt
ADDED = "ML Q95 + GARCH feature"
TAU = prior.TAU


def forecast_vol_ratio(data, markets, year, fits):
    """Forecast the one-contract t+1 to t+2 USD move scale using closes through t."""
    calendar = data["calendar"]
    ratio = np.full_like(data["v20"], np.nan)
    fit_audit = []
    cutoff = pd.Timestamp(year-4, 12, 31)
    for i, market in enumerate(bt.MARKETS):
        if market not in markets:
            continue
        idx = np.flatnonzero(np.isfinite(data["dollar_changes"][:, i]))
        moves = data["dollar_changes"][idx, i]
        n = np.searchsorted(calendar[idx], cutoff, side="right")
        key = (year, market)
        if key not in fits:
            fits[key] = garch.fit_garch(moves[:n])
        params, scale, *_ = fits[key]
        sigma = garch.two_step_volatility(moves, params, scale)
        first_test = np.searchsorted(calendar[idx], pd.Timestamp(year, 1, 1)) + 1
        np.testing.assert_allclose(sigma[:first_test],
            garch.two_step_volatility(moves[:first_test], params, scale), rtol=1e-12, atol=0)
        assert calendar[idx[n-1]] <= cutoff
        ratio[idx, i] = sigma / data["v20"][idx, i]
        fit_audit.append(dict(test_year=year, market=market, fit_rows=n,
            last_fit_close=calendar[idx[n-1]], omega=params[0], alpha=params[1], beta=params[2]))
    return ratio, fit_audit


def fit_fold(data, markets, year, base, ratio, *, linear_alphas=()):
    label, direction, release, windows, masks = prior.split_masks(data, markets, year)
    calendar = data["calendar"]
    features = np.concatenate((data["features"], direction[..., None]), axis=2)
    train = masks["train"]
    validate = masks["validation"].copy()
    for i, market in enumerate(bt.MARKETS):
        if market in markets:
            good = np.isfinite(label[:, i]) & data["label_ok"][:, i]
            hist, _, _ = prior.rolling_q95(label[:, i], good, release, windows["validation"])
            validate[windows["validation"], i] &= np.isfinite(hist)
    train_rows = np.where(train)[0]
    val_rows = np.where(validate)[0]
    assert release[train_rows].max() <= windows["train"][-1]
    assert release[val_rows].max() <= windows["validation"][-1]
    common = base["common"]
    numeric = features[train][:, :7]
    mean, sd = numeric.mean(axis=0), numeric.std(axis=0)
    sd[sd == 0] = 1
    center, spread = np.nan, np.nan
    if ratio is not None:
        assert np.isfinite(ratio[train | validate | common]).all()
        center, spread = ratio[train].mean(), ratio[train].std()
        assert spread > 0

    def transform(mask):
        original = bt.transform(features[mask], mean, sd)
        if ratio is None:
            return original
        extra = ((ratio[mask] - center) / spread).astype(np.float32)
        return np.column_stack((original, extra))

    xt, xv = transform(train), transform(validate)
    if linear_alphas:
        parameter_key = "selected_alpha"
        estimators = [(alpha, QuantileRegressor(quantile=TAU, alpha=alpha, solver="highs"))
                      for alpha in linear_alphas]
    else:
        parameter_key = "selected_leaves"
        estimators = [(leaves, HistGradientBoostingRegressor(loss="quantile", quantile=TAU, max_iter=60,
            max_leaf_nodes=leaves, min_samples_leaf=80, l2_regularization=1., early_stopping=False,
            random_state=bt.SEED)) for leaves in (7, 15)]
    candidates = []
    for parameter, model in estimators:
        model.fit(xt, label[train])
        candidates.append((mean_pinball_loss(label[validate], model.predict(xv), alpha=TAU), parameter, model))
    loss, parameter, model = min(candidates, key=lambda x: x[:2])
    raw = np.full_like(label, np.nan)
    raw[common] = model.predict(transform(common))
    q95 = raw.copy()
    reference = np.full(len(bt.MARKETS), np.nan)
    audit = []
    for i, market in enumerate(bt.MARKETS):
        if market not in markets:
            continue
        idx = np.flatnonzero(masks["forecast_calibration"][:, i] & common[:, i])
        ref = next(a for a in base["audit"] if a["market"] == market and a["stage"] == "Q95 calibration overlap")
        assert len(idx) == ref["rows"] and len(idx) >= 60
        last = release[idx].max()
        assert last <= windows["forecast_calibration"][-1]
        reference[i] = ref["reference_usd"]
        offset = np.quantile(label[idx, i]-raw[idx, i], TAU)
        q95[:, i] += offset
        audit.append(dict(test_year=year, market=market, train_rows=len(train_rows), validation_rows=len(val_rows),
            last_training_outcome=calendar[release[train_rows].max()],
            last_validation_outcome=calendar[release[val_rows].max()],
            validation_pinball=loss, calibration_rows=len(idx),
            last_calibration_outcome=calendar[last], calibration_offset=offset,
            feature_train_mean=center, feature_train_sd=spread, reference_usd=reference[i],
            **{parameter_key: parameter}))
    weight = np.sqrt(reference / np.maximum(q95*data["v20"], 1.)).clip(.5, 1.5)
    assert np.array_equal(np.isfinite(weight), common)
    prediction = pd.DataFrame(base["forecasts"])
    row = calendar.get_indexer(prediction.date)
    col = prediction.market.map({m: i for i, m in enumerate(bt.MARKETS)}).to_numpy()
    if ratio is not None:
        prediction["garch_vol_ratio"] = ratio[row, col]
    prediction["feature_q95"] = q95[row, col]
    return weight, prediction, audit


def forecast_scores(forecasts):
    compare = {prior.MODEL: "ml_q95", ADDED: "feature_q95"}
    rows = []
    scored = forecasts[forecasts.pair_available & forecasts.actual_loss.notna()]
    assert scored[list(compare.values())].notna().all().all()
    for (universe, year, market), group in scored.groupby(["universe", "test_year", "market"]):
        for name, key in compare.items():
            rows.append(dict(universe=universe, test_year=year, market=market, strategy=name, rows=len(group),
                pinball=mean_pinball_loss(group.actual_loss, group[key], alpha=TAU),
                exceedances=int((group.actual_loss>group[key]).sum())))
    return pd.DataFrame(rows)


def run(output):
    read = lambda name: pd.read_csv(BASE_RESULTS / f"{name}.csv")
    anchor = read("risk_audit")
    prior_ledger = read("ledger").query("strategy == @prior.MODEL")
    prior_summary = read("summary").query("strategy == @prior.MODEL")
    prior_forecasts = read("forecasts")
    data = bt.prepare_data()
    universes = {bt.MARKETS: data, ("NQ", "CL"): prior.market_covariance(data, ("NQ", "CL"))}
    garch_fits, fit_rows, decisions, predictions = {}, [], [], []
    ledgers, summaries, risks = [prior_ledger], [prior_summary], []
    with threadpool_limits(limits=1):
        for markets, inputs in universes.items():
            universe = "/".join(markets)
            folds = {}
            for year in garch.TEST_YEARS:
                base = prior.downside_fold(inputs, markets, year)
                ratio, fit_audit = forecast_vol_ratio(inputs, markets, year, garch_fits)
                weight, forecast, fold_audit = fit_fold(inputs, markets, year, base, ratio)
                old = prior_forecasts[(prior_forecasts.universe == universe) & (prior_forecasts.test_year == year)]
                assert old[["market", "date"]].astype(str).reset_index(drop=True).equals(
                    forecast[["market", "date"]].astype(str).reset_index(drop=True))
                np.testing.assert_allclose(forecast.ml_q95, old.ml_q95, rtol=1e-12, atol=1e-12, equal_nan=True)
                np.testing.assert_allclose(forecast.actual_loss, old.actual_loss, rtol=1e-12, atol=1e-12, equal_nan=True)
                folds[year] = base, weight
                predictions.append(forecast.assign(universe=universe))
                fit_rows.extend(dict(row, universe=universe) for row in fit_audit)
                decisions.extend(dict(row, universe=universe) for row in fold_audit)
                print(f"Fitted {universe}, test year {year}", flush=True)
            cases = ((0, .10), (1, None)) if markets == bt.MARKETS else ((2, .10),)
            for i, cap in cases:
                scenario = prior.SCENARIOS[i]
                base_risk = anchor[anchor.scenario.eq(scenario)]
                ledger, summary, risk = garch.evaluate_q95_overlay(
                    inputs, markets, folds, cap, scenario, base_risk, strategy=ADDED)
                ledgers.append(ledger)
                summaries.append(summary)
                risks.extend([base_risk[base_risk.strategy.eq(prior.MODEL)], risk])
                print(f"Completed {scenario}", flush=True)
    ledger = pd.concat(ledgers, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True).drop(columns="test_prior_cov_risk_pct")
    measured = ledger.groupby(["scenario", "strategy"]).prior_cov_risk.mean().mul(100)
    summary = summary.merge(measured.rename("test_prior_cov_risk_pct").reset_index(),
                            on=["scenario", "strategy"], validate="one_to_one")
    forecasts = pd.concat(predictions, ignore_index=True)
    artifacts = dict(ledger=ledger, summary=summary, forecasts=forecasts,
        forecast_scores=forecast_scores(forecasts), risk_audit=pd.concat(risks, ignore_index=True),
        garch_fit_audit=pd.DataFrame(fit_rows), feature_fit_audit=pd.DataFrame(decisions),
        feature_es95_inference=garch.paired_inference(ledger, ((ADDED, prior.MODEL),)))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in artifacts.items():
        frame.to_csv(output/f"{name}.csv", index=False)
    return artifacts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=PROJECT/"results")
    run(cli.parse_args().output)
