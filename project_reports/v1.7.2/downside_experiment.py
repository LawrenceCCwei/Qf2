"""Matched whole-contract downside forecast comparison, Qf2 v1.7.2."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_pinball_loss
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parent
sys.path[:0] = [str(PROJECT.parent / version) for version in ("v1.3", "v1.6")]
import stage2_backtest as bt
from portfolio_risk_cap import cap_target, estimated_risk
from stage2_risk import market_covariance

EWMA, HIST, MODEL = "EWMA", "Historical Q95", "ML Q95"
FORECASTS = (EWMA, HIST, MODEL)
TAU = .95
GRID = np.arange(65, 151, 5) / 100
SCENARIOS = ("Three markets, 10%", "Three markets, uncapped", "NQ/CL, 10%")


def split_masks(data, universe, year, *, test_end=None):
    dates = data["calendar"]
    release_idx = np.arange(len(dates)) + 2
    released = np.full(len(dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    released[:-2] = dates.to_numpy()[2:]
    active = np.isin(bt.MARKETS, universe)
    direction = np.sign(data["trend252"])
    label = np.full_like(direction, np.nan)
    label[:-2] = (-direction[:-2] * bt.MULT * (data["close"][2:] - data["close"][1:-1])
                  / data["v20"][:-2])
    valid = data["label_ok"] & active & np.isfinite(label) & (direction != 0)
    bounds = {
        "train": (dates[0], pd.Timestamp(year-4, 12, 31)),
        "validation": (pd.Timestamp(year-3, 1, 1), pd.Timestamp(year-3, 12, 31)),
        "forecast_calibration": (pd.Timestamp(year-2, 1, 1), pd.Timestamp(year-2, 12, 31)),
        "risk_matching": (pd.Timestamp(year-1, 1, 1), pd.Timestamp(year-1, 12, 31)),
        "test": (pd.Timestamp(year, 1, 1), min(bt.TEST_END, pd.Timestamp(year, 12, 31) if test_end is None else test_end)),
    }
    windows, masks = {}, {}
    for name, (start, end) in bounds.items():
        window = (dates >= start) & (dates <= end)
        completed = released <= end.to_datetime64()
        windows[name] = np.flatnonzero(window)
        masks[name] = valid & (window & completed)[:, None]
    return label, direction, release_idx, windows, masks


def rolling_q95(label, valid, release, asof):
    """Take the per-market sample 95th percentile of the latest completed labels.

    The trailing window holds up to 504 valid labels, with a minimum of 252.
    A label enters the window when its holding-period loss becomes observable.
    """
    valid_rows = np.flatnonzero(valid)
    completed = np.searchsorted(release[valid_rows], asof, side="right")
    counts = np.minimum(completed, 504)
    prediction = np.full(len(asof), np.nan)
    for i in np.flatnonzero(counts >= 252):
        end = completed[i]
        rows = valid_rows[end-counts[i]:end]
        assert release[rows[-1]] <= asof[i]
        prediction[i] = np.quantile(label[rows], TAU)
    latest = np.full(len(asof), -1)
    available = completed > 0
    latest[available] = release[valid_rows[completed[available]-1]]
    return prediction, counts, latest


def downside_fold(data, markets, year, *, test_end=None):
    label, direction, release, windows, masks = split_masks(data, markets, year, test_end=test_end)
    dates = data["calendar"]
    active = np.isin(bt.MARKETS, markets)
    features = np.concatenate((data["features"], direction[..., None]), axis=2)
    train, valid = masks["train"], masks["validation"]
    training_features = features[train]
    mean = training_features[:, :7].mean(axis=0)
    sd = training_features[:, :7].std(axis=0)
    sd[sd == 0] = 1
    xt = bt.transform(training_features, mean, sd)
    audit = []
    for stage, mask in masks.items():
        for i in np.flatnonzero(active):
            rows = np.flatnonzero(mask[:, i])
            if stage == "train":
                assert len(rows) >= 1250 and (dates[rows[-1]] - dates[rows[0]]).days > 5*365.25
            assert len(rows) and release[rows[-1]] <= windows[stage][-1]
            audit.append(dict(test_year=year, market=bt.MARKETS[i], stage=stage, rows=len(rows),
                              first_decision=dates[rows[0]], latest_outcome=dates[release[rows[-1]]]))
    all_dates = np.concatenate([windows[k] for k in ("validation","forecast_calibration","risk_matching","test")])
    hist = np.full(label.shape, np.nan)
    counts = np.zeros(label.shape, dtype=int)
    last = np.full(label.shape, -1, dtype=int)
    for i in np.flatnonzero(active):
        good = np.isfinite(label[:, i]) & data["label_ok"][:, i]
        hist[all_dates, i], counts[all_dates, i], last[all_dates, i] = rolling_q95(
            label[:, i], good, release, all_dates)
    valid = valid & np.isfinite(hist)
    xv = bt.transform(features[valid], mean, sd)
    assert valid.any()
    candidates = []
    for leaves in (7, 15):
        model = HistGradientBoostingRegressor(loss="quantile", quantile=TAU,
            max_iter=60, max_leaf_nodes=leaves, min_samples_leaf=80, l2_regularization=1.,
            early_stopping=False, random_state=bt.SEED).fit(xt, label[train])
        error = mean_pinball_loss(label[valid], model.predict(xv), alpha=TAU)
        candidates.append((error, leaves, model))
    validation_loss, leaves, model = min(candidates, key=lambda item: (item[0], item[1]))
    eligible = data["feature_ok"] & active & np.isfinite(direction) & direction.astype(bool)
    model_q = np.full(label.shape, np.nan)
    chosen_dates = np.zeros(len(dates), dtype=bool)
    chosen_dates[all_dates] = True
    usable = eligible & chosen_dates[:, None]
    model_q[usable] = model.predict(bt.transform(features[usable], mean, sd))
    hist[~eligible] = np.nan

    cal_dates, match_dates, test_dates = (windows[k] for k in ("forecast_calibration","risk_matching","test"))
    observed = np.where(masks["forecast_calibration"][cal_dates],
                        np.abs(label[cal_dates]) * data["v20"][cal_dates], np.nan)
    # At zero directional signal the downside label is absent. Use the shared completed
    # calibration sample for the EWMA mapping; it forecasts absolute moves as before.
    ewma, _, _ = bt.risk_multiplier(
        data["ewma"][cal_dates], observed, cal_dates, data["ewma"])
    raw = (hist, model_q)
    offsets = np.full((2, 3), np.nan)
    reference = np.full(3, np.nan)
    for i in np.flatnonzero(active):
        common = masks["forecast_calibration"][:, i] & np.isfinite(hist[:,i]) & np.isfinite(model_q[:,i])
        count = int(common.sum())
        if count >= 60:
            reference[i] = max(1., np.quantile(label[common,i]*data["v20"][common,i], TAU))
            offsets[:,i] = [np.quantile(label[common,i] - q[common,i], TAU) for q in raw]
        audit.append(dict(test_year=year, market=bt.MARKETS[i], stage="Q95 calibration overlap",
            rows=count, usable=count>=60, historical_offset=offsets[0,i], ml_offset=offsets[1,i],
            reference_usd=reference[i], leaves=leaves, validation_pinball=validation_loss))
    calibrated = [q + adjustment for q, adjustment in zip(raw, offsets)]
    common = np.isfinite(calibrated[0]) & np.isfinite(calibrated[1])
    q_weights = [np.sqrt(reference / np.maximum(q * data["v20"], 1.)).clip(.5, 1.5)
                 for q in calibrated]
    forecast_rows = []
    for i in np.flatnonzero(active):
        for d in test_dates:
            outcome = release[d]
            eligible_label = masks["test"][d,i]
            forecast_rows.append(dict(test_year=year, date=dates[d], market=bt.MARKETS[i],
                 label_outcome=dates[outcome] if outcome < len(dates) else pd.NaT,
                 latest_history_outcome=dates[last[d,i]] if last[d,i]>=0 else pd.NaT,
                 history_pool_count=counts[d,i], actual_loss=label[d,i] if eligible_label else np.nan,
                 historical_raw=hist[d,i], ml_raw=model_q[d,i], historical_q95=calibrated[0][d,i],
                 ml_q95=calibrated[1][d,i], pair_available=bool(common[d,i]),
                 fallback_reason="" if common[d,i] else
                     "insufficient calibration" if not np.isfinite(reference[i]) else
                     "ineligible decision/features" if not eligible[d,i] else
                     "insufficient historical labels" if counts[d,i]<252 else "missing forecast"))
    return dict(match=match_dates, test=test_dates, ewma=ewma, q_weights=q_weights, common=common,
                audit=audit, forecasts=forecast_rows, calibrated_tree=calibrated[1])


def cap_filter(cap):
    if cap is None:
        return None

    def apply_cap(name, index, target, eligible, cov):
        return cap_target(target, eligible, cov, cap)[0] if np.isfinite(cov).all() else target
    return apply_cap


def weights_for(fold, method, scale):
    if method == EWMA:
        return fold["ewma"]
    raw = fold["q_weights"][(HIST, MODEL).index(method)]
    return np.where(fold["common"], raw * scale, fold["ewma"])


def calibrate_positions(data, markets, fold, filter_positions):
    names = {(method, scale): f"{method} {scale}" for method in (HIST, MODEL) for scale in GRID}
    candidates = {name: weights_for(fold, method, scale) for (method,scale),name in names.items()}
    candidates[EWMA] = fold["ewma"]
    ledger = bt.simulate(data, candidates, markets=markets, strategies=tuple(candidates),
                         score_dates=fold["match"], liquidate=False, position_filter=filter_positions)
    means = ledger.groupby("strategy").prior_cov_risk.mean()
    reference = means[EWMA]
    assert np.isfinite(reference)
    selected = {EWMA: (1., float(reference))}
    for method in (HIST, MODEL):
        scale = min(GRID, key=lambda v: (round(abs(means[names[method,v]]-reference),12), abs(v-1), v))
        selected[method] = (float(scale), float(means[names[method,scale]]))
    return selected


def evaluate_scenario(data, markets, folds, cap, scenario):
    filter_positions = cap_filter(cap)
    final_weights = {name: np.ones_like(data["close"]) for name in FORECASTS}
    risk_rows, trace = [], []
    for year, fold in folds.items():
        choices = calibrate_positions(data, markets, fold, filter_positions)
        for method, (scale, achieved) in choices.items():
            final_weights[method][fold["test"]] = weights_for(fold, method, scale)[fold["test"]]
            risk_rows.append(dict(scenario=scenario, year=year, strategy=method, scale=scale,
                calibration_risk_pct=100*achieved, calibration_gap_pp=100*(achieved-choices[EWMA][1])))

    def log_decision(name, i, proposed, admitted, final):
        for j, market in enumerate(bt.MARKETS):
            if market in markets:
                trace.append(dict(scenario=scenario, date=data["calendar"][i], strategy=name, market=market,
                    continuous=proposed[j], continuous_risk_pct=100*estimated_risk(proposed,data["cov"][i]),
                    multiplier=final_weights[name][i,j], rounded=int(np.trunc(proposed[j])),
                    notional_admitted=admitted[j], final_target=final[j]))

    ledger = bt.simulate(data, final_weights, markets=markets, strategies=FORECASTS,
                         position_filter=filter_positions, decision_trace=log_decision)
    ledger["scenario"] = scenario
    assert ledger.groupby("strategy").date.nunique().eq(731).all()
    if "GC" not in markets:
        assert ledger.position_GC.eq(0).all()
    trace = pd.DataFrame(trace)
    idx = data["calendar"].get_indexer(trace.date)
    trace["fill_date"] = data["calendar"][idx + 1]
    before = ledger[["date","strategy",*[f"position_{m}" for m in bt.MARKETS]]].copy()
    before["date"] = pd.to_datetime(before.date)
    held = before.melt(id_vars=["date","strategy"],var_name="market",value_name="held_after_fill")
    held["market"] = held.market.str.removeprefix("position_")
    held = held.sort_values("date")
    held["filled_delta"] = held.groupby(["strategy","market"]).held_after_fill.diff()
    trace = trace.merge(held.rename(columns={"date":"fill_date"}),on=["fill_date","strategy","market"],
                        how="left",validate="one_to_one")
    assert trace.held_after_fill.notna().all()
    test_year = pd.to_datetime(ledger.date).dt.year
    risk_test = ledger.assign(year=test_year).groupby(["year","strategy"]).prior_cov_risk.mean()
    cont = (trace.assign(year=trace.date.dt.year).drop_duplicates(["strategy","date"])
            .groupby(["year","strategy"]).continuous_risk_pct.mean())
    for row in risk_rows:
        year,name = row["year"],row["strategy"]
        row["test_risk_pct"] = 100*risk_test[year,name]
        row["test_gap_pp"] = 100*(risk_test[year,name]-risk_test[year,EWMA])
        row["test_continuous_target_gap_pp"] = cont[year,name]-cont[year,EWMA]
    measures = bt.summarize(ledger)
    measures["scenario"] = scenario
    measures["es95_pct"] = measures.strategy.map(ledger.groupby("strategy").net_pnl.apply(
        lambda s: tail_loss(s.to_numpy()/bt.CAPITAL)))
    growth = (1+measures.cumulative_net_pnl/bt.CAPITAL)**(252/measures.test_dates)-1
    measures["calmar"] = growth/measures.max_drawdown.where(measures.max_drawdown>0)
    flat = ledger[[f"position_{m}" for m in bt.MARKETS]].eq(0).all(axis=1)
    measures["flat_pct"] = measures.strategy.map(100*flat.groupby(ledger.strategy).mean())
    return ledger, measures, trace, pd.DataFrame(risk_rows)


def tail_loss(returns):
    count = max(1, math.floor((1-TAU)*returns.shape[-1]))
    return -100*np.partition(returns,count-1,axis=-1)[...,:count].mean(axis=-1)


def holm(p_values):
    order = np.argsort(p_values)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1.,np.maximum.accumulate(
        np.asarray(p_values)[order] * np.arange(len(order),0,-1)))
    return adjusted


def inference(ledger, *, tail_metric=tail_loss):
    tests = (
        (0, MODEL, HIST), (0, MODEL, EWMA), (0, HIST, EWMA),
        (1, MODEL, HIST), (2, MODEL, HIST), (2, MODEL, EWMA),
    )
    wide = ledger.pivot(index="date",columns=["scenario","strategy"],values="net_pnl")/bt.CAPITAL
    rng = np.random.default_rng(bt.SEED)
    size = len(wide)
    starts = rng.integers(0,size,size=(10_000,math.ceil(size/20)))
    indices = ((starts[...,None]+np.arange(20))%size).reshape(10_000,-1)[:,:size]
    batches = np.array_split(indices,313)
    sampled = {
        key: np.concatenate([tail_metric(wide[key].to_numpy()[b]) for b in batches])
        for key in wide.columns
    }
    rows = []
    for j, (i,treatment,control) in enumerate(tests):
        a,b=(SCENARIOS[i],treatment),(SCENARIOS[i],control)
        observed = tail_metric(wide[a].to_numpy())-tail_metric(wide[b].to_numpy())
        draws = sampled[a]-sampled[b]
        tail = .025 if j==0 else .005
        low,high = np.quantile(draws,[tail,1-tail])
        p = (1+np.count_nonzero(np.abs(draws-observed)>=abs(observed)))/(1+len(draws))
        rows.append(dict(scenario=a[0], treatment=treatment, control=control,
            family="primary" if j==0 else "secondary", delta_es95_pp=observed,
            ci_low_pp=low, ci_high_pp=high, centered_bootstrap_p=p))
    report = pd.DataFrame(rows)
    report.loc[1:,"holm_p"] = holm(report.loc[1:,"centered_bootstrap_p"].to_numpy())
    return report


def forecast_scores(forecasts):
    summary = []
    for (universe,market), group in forecasts.groupby(["universe","market"],sort=False):
        common = group[group.pair_available & group.actual_loss.notna()]
        for key, name in (("historical_q95",HIST),("ml_q95",MODEL)):
            complete = group.actual_loss.notna()
            summary.append(dict(universe=universe, market=market, model=name,
                common_rows=len(common), valid_outcomes=int(complete.sum()),
                available_fraction=group.loc[complete,key].notna().mean(),
                pinball=mean_pinball_loss(common.actual_loss,common[key],alpha=TAU),
                exceedance=(common.actual_loss>common[key]).mean()))
    return pd.DataFrame(summary)


def funnel(trace):
    columns = ["multiplier","continuous","rounded","notional_admitted","final_target",
               "held_after_fill","filled_delta"]
    joined = trace[trace.strategy.isin([HIST,MODEL])].pivot(
        index=["scenario","date","market"],columns="strategy",values=columns)
    different = pd.DataFrame({k: ~np.isclose(joined[k][HIST],joined[k][MODEL],atol=1e-10,rtol=0)
                              for k in columns},index=joined.index)
    grouped = different.groupby(["scenario","market"],sort=False)
    result = grouped.sum().add_suffix("_changed_days")
    result["decision_days"] = grouped.size()
    return result.reset_index()


def run(output):
    output.mkdir(exist_ok=True,parents=True)
    original = bt.prepare_data()
    universes = {bt.MARKETS: original, ("NQ","CL"): market_covariance(original, ("NQ","CL"))}
    audit, predictions, results = [], [], []
    for markets,data in universes.items():
        name = "/".join(markets)
        folds = {}
        with threadpool_limits(limits=1):
            for year in (2024,2025,2026):
                fold = downside_fold(data,markets,year)
                folds[year] = fold
                audit.extend(dict(row,universe=name) for row in fold["audit"])
                predictions.extend(dict(row,universe=name) for row in fold["forecasts"])
                print(f"Fitted {name}, fold {year}",flush=True)
        cases = ((0,.10),(1,None)) if markets==bt.MARKETS else ((2,.10),)
        for i, cap in cases:
            results.append(evaluate_scenario(data,markets,folds,cap,SCENARIOS[i]))
            print(f"Completed {SCENARIOS[i]}",flush=True)
    ledger, summary, trace, risk_audit = [pd.concat(parts,ignore_index=True) for parts in zip(*results)]
    forecasts = pd.DataFrame(predictions)
    for col in ("latest_history_outcome","date"):
        forecasts[col] = pd.to_datetime(forecasts[col])
    assert forecasts.latest_history_outcome.le(forecasts.date).all()
    diagnostics = funnel(trace)
    fallback = forecasts.assign(fallback=~forecasts.pair_available).groupby(
        ["universe","market"]).fallback.sum()
    diagnostics["fallback_test_days"] = [
        fallback.loc["NQ/CL" if scenario==SCENARIOS[2] else "NQ/GC/CL",market]
        for scenario,market in zip(diagnostics.scenario,diagnostics.market)]
    scores = forecast_scores(forecasts)
    intervals = inference(ledger)
    artifacts = dict(ledger=ledger, summary=summary, execution_trace=trace, risk_audit=risk_audit,
        training_calibration_audit=pd.DataFrame(audit), forecasts=forecasts,
        funnel=diagnostics, forecast_scores=scores, es95_inference=intervals)
    for name,frame in artifacts.items():
        frame.to_csv(output/f"{name}.csv",index=False)
    return summary, scores, intervals, risk_audit, diagnostics
