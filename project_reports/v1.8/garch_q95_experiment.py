"""Qf2 v1.8. Extend the frozen whole-contract study with a GARCH Q95 control."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.metrics import mean_pinball_loss
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT.parent / "v1.7.2"))
import downside_experiment as prior

bt = prior.bt
GARCH = "GARCH Q95"
TAU = prior.TAU
MAX_PERSISTENCE = 0.999
SENSITIVITY_LIMITS = (0.995, 0.9995)
BLOCK_DAYS = 20
BOOTSTRAP_DRAWS = 10_000
TEST_YEARS = (2024, 2025, 2026)


def conditional_variance(squared, params):
    """h[i] is the variance of move i conditional on moves through i-1."""
    omega, alpha, beta = params
    initial = squared[: min(len(squared), 20)].mean()
    states, _ = lfilter([1.0], [1.0, -beta], omega + alpha * squared[:-1],
                        zi=[beta * max(initial, 1e-8)])
    return np.r_[max(initial, 1e-8), states]


def fit_garch(train, limit=MAX_PERSISTENCE):
    """Stationary, zero-mean GARCH(1,1) with Gaussian quasi-likelihood."""
    if len(train) < 1_250 or not np.isfinite(train).all():
        raise ValueError("GARCH requires at least 1,250 finite training moves")
    scale = float(train.std())
    if scale <= 0:
        raise ValueError("GARCH training moves have zero variance")
    moves = train / scale
    squared = moves**2

    def objective(params):
        h = conditional_variance(squared, params)
        return .5 * np.mean(np.log(h) + squared / h)

    bounds = ((1e-8, 10), (0, limit), (0, limit))
    constraint = {"type": "ineq", "fun": lambda p: limit - p[1] - p[2]}
    fits = [minimize(objective, x0, method="SLSQP", bounds=bounds,
                     constraints=constraint, options={"ftol": 1e-11, "maxiter": 500})
            for x0 in ((.02, .08, .90), (.04, .18, .78), (.10, .05, .85))]
    valid = [f for f in fits if f.success and np.isfinite(f.fun)
             and f.x[1] + f.x[2] <= limit + 1e-8]
    if not valid:
        raise RuntimeError(f"GARCH failed to converge: {[f.message for f in fits]}")
    fit = min(valid, key=lambda f: f.fun)
    innovations = moves[20:] / np.sqrt(conditional_variance(squared, fit.x)[20:])
    # s=+1 uses the lower return tail; s=-1 uses the upper return tail.
    long_q, short_q = np.quantile(-innovations, TAU), np.quantile(innovations, TAU)
    return fit.x, scale, long_q, short_q, fit.fun


def two_step_volatility(moves, params, scale):
    """At each close t, forecast volatility of the single move at t+2."""
    omega, alpha, beta = params
    squared = (moves / scale)**2
    h = conditional_variance(squared, params)
    h_next = omega + alpha * squared + beta * h
    return scale * np.sqrt(omega + (alpha + beta) * h_next)


def garch_fold(data, markets, year, base, fits, limit=MAX_PERSISTENCE):
    label, direction, release, windows, masks = prior.split_masks(data, markets, year)
    calendar = data["calendar"]
    cutoff = pd.Timestamp(year-4, 12, 31)
    raw = np.full_like(label, np.nan)
    q95 = np.full_like(label, np.nan)
    q_weight = np.full_like(label, np.nan)
    audit = []
    for market in markets:
        i = bt.MARKETS.index(market)
        rows = np.flatnonzero(np.isfinite(data["dollar_changes"][:, i]))
        moves = data["dollar_changes"][rows, i]
        n = int(np.searchsorted(calendar[rows], cutoff, side="right"))
        train = moves[:n]
        key = (limit, year, market)
        if key not in fits:
            fits[key] = fit_garch(train, limit)
        params, scale, long_q, short_q, loss = fits[key]
        vol = two_step_volatility(moves, params, scale)
        # Appending observations after the test starts must leave all earlier forecasts fixed.
        prefix = int(np.searchsorted(rows, windows["test"][0], side="right"))
        np.testing.assert_allclose(vol[:prefix], two_step_volatility(moves[:prefix], params, scale),
                                   rtol=1e-12, atol=0)
        signed_q = np.where(direction[rows, i] > 0, long_q, short_q)
        eligible = base["common"][rows, i]
        raw[rows[eligible], i] = (vol * signed_q / data["v20"][rows, i])[eligible]
        calibration = masks["forecast_calibration"][:, i] & base["common"][:, i]
        ref = next(a for a in base["audit"] if a["market"] == market
                   and a["stage"] == "Q95 calibration overlap")
        assert calibration.sum() == ref["rows"] and calibration.sum() >= 60
        assert np.isfinite(raw[base["common"][:, i], i]).all()
        offset = np.quantile(label[calibration, i] - raw[calibration, i], TAU)
        q95[:, i] = raw[:, i] + offset
        reference = ref["reference_usd"]
        q_weight[:, i] = np.sqrt(reference / np.maximum(q95[:, i]*data["v20"][:, i], 1.)).clip(.5, 1.5)
        last_calibration = calendar[release[np.flatnonzero(calibration)[-1]]]
        assert calendar[rows[n-1]] <= cutoff and last_calibration <= calendar[windows["forecast_calibration"][-1]]
        audit.append(dict(test_year=year, market=market, fit_rows=n, first_fit_close=calendar[rows[0]],
            last_fit_close=calendar[rows[n-1]], fit_cutoff=cutoff, omega=params[0], alpha=params[1],
            beta=params[2], persistence=params[1]+params[2], persistence_limit=limit,
            train_move_sd_usd=scale,
            train_quasi_loss=loss, long_innovation_q95=long_q, short_innovation_q95=short_q,
            calibration_rows=int(calibration.sum()), last_calibration_outcome=last_calibration,
            calibration_offset=offset, reference_usd=reference,
            common_test_forecast_rows=int(base["common"][base["test"], i].sum())))

    # Preserve the original strategies' common supported dates and symmetric EWMA fallback.
    assert np.array_equal(np.isfinite(q_weight), base["common"])
    forecasts = pd.DataFrame(base["forecasts"])
    d = calendar.get_indexer(forecasts.date)
    i = forecasts.market.map({m: j for j, m in enumerate(bt.MARKETS)}).to_numpy()
    forecasts["garch_raw"] = raw[d, i]
    forecasts["garch_q95"] = q95[d, i]
    return q_weight, forecasts, audit


def evaluate_q95_overlay(data, markets, folds, cap, scenario, baseline_risk, *, strategy):
    filter_positions = prior.cap_filter(cap)
    combined = np.ones_like(data["close"])
    audit = []
    for year, (base, q_weight) in folds.items():
        candidates = {f"{strategy} {scale:.2f}": np.where(base["common"], q_weight*scale, base["ewma"])
                      for scale in prior.GRID}
        match = bt.simulate(data, candidates, markets=markets, strategies=tuple(candidates),
                            score_dates=base["match"], liquidate=False, position_filter=filter_positions)
        means = match.groupby("strategy").prior_cov_risk.mean()
        control = baseline_risk[baseline_risk.year.eq(year)].set_index("strategy")
        reference = control.loc[prior.EWMA, "calibration_risk_pct"] / 100
        def distance(scale):
            achieved = means[f"{strategy} {scale:.2f}"]
            return round(abs(achieved-reference), 12), abs(scale-1), scale
        scale = min(prior.GRID, key=distance)
        name = f"{strategy} {scale:.2f}"
        achieved = means[name]
        combined[base["test"]] = candidates[name][base["test"]]
        audit.append(dict(scenario=scenario, year=year, strategy=strategy, scale=scale,
                          calibration_risk_pct=100*achieved, calibration_gap_pp=100*(achieved-reference)))
    ledger = bt.simulate(data, {strategy: combined}, markets=markets, strategies=(strategy,),
                         position_filter=filter_positions)
    ledger["scenario"] = scenario
    test_risk = 100*ledger.groupby(pd.to_datetime(ledger.date).dt.year).prior_cov_risk.mean()
    ewma = baseline_risk[baseline_risk.strategy.eq(prior.EWMA)].set_index("year").test_risk_pct
    for a in audit:
        a["test_risk_pct"] = test_risk[a["year"]]
        a["test_gap_pp"] = a["test_risk_pct"] - ewma[a["year"]]
    summary = bt.summarize(ledger).assign(scenario=scenario,
        es95_pct=prior.tail_loss(ledger.net_pnl.to_numpy()/bt.CAPITAL))
    growth = (1+summary.cumulative_net_pnl/bt.CAPITAL)**(252/summary.test_dates)-1
    summary["calmar"] = growth/summary.max_drawdown.where(summary.max_drawdown>0)
    summary["flat_pct"] = 100*ledger[[f"position_{m}" for m in bt.MARKETS]].eq(0).all(axis=1).mean()
    return ledger, summary, pd.DataFrame(audit)


def evaluate_garch(data, markets, folds, cap, scenario, baseline_risk):
    return evaluate_q95_overlay(data, markets, folds, cap, scenario, baseline_risk, strategy=GARCH)


def paired_inference(ledger, pairs=((prior.MODEL, GARCH), (GARCH, prior.HIST))):
    """Use the same dates and block draws across the supplied comparisons."""
    names = tuple(dict.fromkeys(model for pair in pairs for model in pair))
    wide = ledger.pivot(index="date", columns=["scenario", "strategy"], values="net_pnl") / bt.CAPITAL
    n = len(wide)
    assert wide.notna().all().all()
    rng = np.random.default_rng(bt.SEED)
    starts = rng.integers(n, size=(BOOTSTRAP_DRAWS, math.ceil(n/BLOCK_DAYS)))
    samples = ((starts[..., None]+np.arange(BLOCK_DAYS)) % n).reshape(BOOTSTRAP_DRAWS, -1)[:, :n]
    batches = np.array_split(samples, 313)
    tail = .05 / (2*len(pairs)*len(prior.SCENARIOS))
    report = []
    for scenario in prior.SCENARIOS:
        observed = {name: prior.tail_loss(wide[scenario, name].to_numpy()) for name in names}
        draws = {name: np.concatenate([prior.tail_loss(wide[scenario, name].to_numpy()[batch])
                                      for batch in batches]) for name in observed}
        for treatment, control in pairs:
            point = observed[treatment]-observed[control]
            difference = draws[treatment]-draws[control]
            low, high = np.quantile(difference, [.025, .975])
            adjusted_low, adjusted_high = np.quantile(difference, [tail, 1-tail])
            p = (1+np.count_nonzero(np.abs(difference-point) >= abs(point))) / (1+len(difference))
            report.append(dict(scenario=scenario, treatment=treatment, control=control,
                delta_es95_pp=point, ci95_low_pp=low, ci95_high_pp=high,
                simultaneous_low_pp=adjusted_low, simultaneous_high_pp=adjusted_high,
                centered_bootstrap_p=p))
    result = pd.DataFrame(report)
    result["holm_p"] = prior.holm(result.centered_bootstrap_p)
    return result


def tail_attribution(ledger):
    """Net additive attribution on each strategy's tail and on common historical stress dates."""
    results, stress_dates = [], []
    for scenario, group in ledger.groupby("scenario", sort=False):
        count = math.floor((1-TAU)*group[group.strategy.eq(prior.HIST)].date.nunique())
        markets = [market for market in bt.MARKETS if market != "GC" or scenario != prior.SCENARIOS[2]]
        hist_tail = group[group.strategy.eq(prior.HIST)].nsmallest(count, "net_pnl").date
        for mode, selected in (("own_es95_tail", None), ("historical_common_stress", hist_tail)):
            for name, model in group.groupby("strategy", sort=False):
                tail = (model.nsmallest(count, "net_pnl") if selected is None
                        else model[model.date.isin(selected)])
                assert len(tail) == count
                subtotal = 0.0
                for market in markets:
                    contribution = -(tail[f"gross_pnl_{market}"] - tail[f"cost_{market}"]).mean()
                    subtotal += contribution
                    results.append(dict(scenario=scenario, sample=mode, strategy=name, market=market,
                                        tail_days=count, average_loss_usd=contribution,
                                        contribution_pp=100*contribution/bt.CAPITAL))
                np.testing.assert_allclose(subtotal, -tail.net_pnl.mean(), atol=1e-8)
                stress_dates.extend(dict(scenario=scenario, sample=mode, strategy=name,
                                         date=row.date, net_pnl=row.net_pnl)
                                    for row in tail.itertuples())
    return pd.DataFrame(results), pd.DataFrame(stress_dates)


def run(output):
    data = bt.prepare_data()
    fits, forecasts, forecast_audit, ledgers, summaries, risks = {}, [], [], [], [], []
    sensitivity, sensitivity_fits = [], []
    universes = {bt.MARKETS: data, ("NQ", "CL"): prior.market_covariance(data, ("NQ", "CL"))}
    with threadpool_limits(limits=1):
        for markets, inputs in universes.items():
            universe = "/".join(markets)
            folds = {}
            alternative_folds = {limit: {} for limit in SENSITIVITY_LIMITS}
            for year in TEST_YEARS:
                base = prior.downside_fold(inputs, markets, year)
                weights, prediction, audit = garch_fold(inputs, markets, year, base, fits)
                folds[year] = (base, weights)
                forecasts.append(prediction.assign(universe=universe))
                forecast_audit.extend(dict(r, universe=universe) for r in audit)
                for limit, alt in alternative_folds.items():
                    alternative, _, fits_audit = garch_fold(inputs, markets, year, base, fits, limit)
                    alt[year] = (base, alternative)
                    sensitivity_fits.extend(dict(r, universe=universe) for r in fits_audit)
                print(f"Fitted {universe} {year}", flush=True)
            cases = ((0, .10), (1, None)) if markets == bt.MARKETS else ((2, .10),)
            for i, cap in cases:
                scenario = prior.SCENARIOS[i]
                base_folds = {year: fold[0] for year, fold in folds.items()}
                ledger, summary, _, risk = prior.evaluate_scenario(inputs, markets, base_folds, cap, scenario)
                added_ledger, added_summary, added_risk = evaluate_garch(inputs, markets, folds, cap, scenario, risk)
                ledgers.extend([ledger, added_ledger])
                summaries.extend([summary, added_summary])
                risks.extend([risk, added_risk])
                ml_es = summary.loc[summary.strategy.eq(prior.MODEL), "es95_pct"].iloc[0]
                for limit, alt in alternative_folds.items():
                    alt_ledger, alt_summary, _ = evaluate_garch(inputs, markets, alt, cap, scenario, risk)
                    sensitivity.append(alt_summary.assign(persistence_limit=limit,
                        ml_minus_garch_es95_pp=ml_es-alt_summary.es95_pct,
                        mean_prior_cov_risk_pct=100*alt_ledger.prior_cov_risk.mean()))
                print(f"Completed {scenario}", flush=True)
    ledger = pd.concat(ledgers, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    forecasts = pd.concat(forecasts, ignore_index=True)
    scores = prior.forecast_scores(forecasts)
    for (universe, market), group in forecasts.groupby(["universe", "market"], sort=False):
        complete = group.actual_loss.notna()
        common = group[group.pair_available & complete]
        scores.loc[len(scores)] = dict(universe=universe, market=market, model=GARCH, common_rows=len(common),
            valid_outcomes=int(complete.sum()), available_fraction=group.loc[complete,"garch_q95"].notna().mean(),
            pinball=mean_pinball_loss(common.actual_loss, common.garch_q95, alpha=TAU),
            exceedance=(common.actual_loss>common.garch_q95).mean())
    contributions, stress_dates = tail_attribution(ledger)
    artifacts = dict(summary=summary, ledger=ledger, forecasts=forecasts, forecast_scores=scores,
        garch_fit_audit=pd.DataFrame(forecast_audit), risk_audit=pd.concat(risks, ignore_index=True),
        baseline_es95_inference=prior.inference(ledger[ledger.strategy.ne(GARCH)]),
        garch_es95_inference=paired_inference(ledger), tail_attribution=contributions, tail_dates=stress_dates,
        garch_persistence_sensitivity=pd.concat(sensitivity, ignore_index=True),
        garch_persistence_fit_audit=pd.DataFrame(sensitivity_fits))
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    for name, frame in artifacts.items():
        frame.to_csv(output/f"{name}.csv", index=False)
    return artifacts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=PROJECT/"results")
    run(cli.parse_args().output)
