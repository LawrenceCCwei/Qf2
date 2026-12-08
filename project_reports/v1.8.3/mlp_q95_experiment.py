"""Qf2 v1.8.3. Add a same-label MLP Q95 architecture comparison."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_pinball_loss
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT.parent / "v1.8"))
import garch_q95_experiment as garch

prior = garch.prior
bt = prior.bt
TAU = prior.TAU
MLP = "MLP Q95"
WIDTHS = (8, 16)
DECAY = 1e-4
NEW_PAIRS = ((MLP, prior.MODEL), (MLP, garch.GARCH))


class QuantileMLP(bt.SmallMLP):
    """Reuse the Stage 2 Adam optimizer with a signed output and pinball loss."""

    @staticmethod
    def _output(output_pre):
        return output_pre

    @staticmethod
    def _output_gradient(prediction, target, output_pre):
        slope = (1-TAU)*(prediction > target) - TAU*(prediction < target)
        return (slope / len(target)).astype(prediction.dtype)[:, None]

    @staticmethod
    def _validation_loss(prediction, target):
        return mean_pinball_loss(target, prediction, alpha=TAU)


def mlp_fold(data, markets, year, base):
    label, direction, release, windows, masks = prior.split_masks(data, markets, year)
    calendar = data["calendar"]
    features = np.concatenate((data["features"], direction[..., None]), axis=2)
    train = masks["train"]
    # Match the tree's validation eligibility without using any Y-2 calibration outcomes.
    validation = masks["validation"].copy()
    for i, market in enumerate(bt.MARKETS):
        if market in markets:
            good = np.isfinite(label[:, i]) & data["label_ok"][:, i]
            historical, _, _ = prior.rolling_q95(label[:, i], good, release, windows["validation"])
            validation[windows["validation"], i] &= np.isfinite(historical)
    train_dates = np.where(train)[0]
    valid_dates = np.where(validation)[0]
    assert len(valid_dates) and release[train_dates].max() <= windows["train"][-1]
    assert release[valid_dates].max() <= windows["validation"][-1]

    continuous = features[train][:, :7]
    mean, sd = continuous.mean(axis=0), continuous.std(axis=0)
    sd[sd == 0] = 1
    xt = bt.transform(features[train], mean, sd)
    xv = bt.transform(features[validation], mean, sd)
    candidates = []
    for width in WIDTHS:
        seed = bt.SEED + year + width * 10
        model = QuantileMLP(width, DECAY, seed).fit(xt, label[train].astype(np.float32), xv, label[validation])
        candidates.append(model)
    selected = min(candidates, key=lambda model: (model.validation_score, model.width))
    candidate_audit = [dict(test_year=year, width=model.width, seed=model.seed, weight_decay=DECAY,
        epochs_run=model.epochs, selected=model is selected, validation_pinball=model.validation_score,
        training_rows=len(train_dates), validation_rows=len(valid_dates),
        latest_train_outcome=calendar[release[train_dates].max()],
        latest_validation_outcome=calendar[release[valid_dates].max()]) for model in candidates]

    common = base["common"]
    raw = np.full_like(label, np.nan)
    raw[common] = selected.predict(bt.transform(features[common], mean, sd))
    assert np.isfinite(raw[common]).all()
    offsets = np.full(len(bt.MARKETS), np.nan)
    references = np.full_like(offsets, np.nan)
    calibration_audit = []
    for i, market in enumerate(bt.MARKETS):
        if market not in markets:
            continue
        rows = np.flatnonzero(masks["forecast_calibration"][:, i] & common[:, i])
        reference = next(a for a in base["audit"] if a["market"] == market
                         and a["stage"] == "Q95 calibration overlap")
        assert len(rows) == reference["rows"] and len(rows) >= 60
        offsets[i] = np.quantile(label[rows, i]-raw[rows, i], TAU)
        references[i] = reference["reference_usd"]
        last = release[rows].max()
        assert last <= windows["forecast_calibration"][-1]
        calibration_audit.append(dict(test_year=year, market=market, calibration_rows=len(rows),
            latest_calibration_outcome=calendar[last], offset=offsets[i], reference_usd=references[i]))
    q95 = raw + offsets
    q_weight = np.sqrt(references / np.maximum(q95*data["v20"], 1.)).clip(.5, 1.5)
    assert np.array_equal(np.isfinite(q_weight), common)
    return q_weight, raw, q95, candidate_audit, calibration_audit


def forecast_scores(forecasts):
    report = []
    models = {prior.HIST: "historical_q95", prior.MODEL: "ml_q95", garch.GARCH: "garch_q95", MLP: "mlp_q95"}
    for (universe, market), group in forecasts.groupby(["universe", "market"], sort=False):
        common = group[group.pair_available & group.actual_loss.notna()]
        assert common[list(models.values())].notna().all().all()
        for name, col in models.items():
            report.append(dict(universe=universe, market=market, model=name, common_rows=len(common),
                exceedance_count=int((common.actual_loss > common[col]).sum()),
                exceedance=(common.actual_loss > common[col]).mean(),
                pinball=mean_pinball_loss(common.actual_loss, common[col], alpha=TAU)))
    return pd.DataFrame(report)


def check_reference(ledger):
    """Check that adding the overlay did not alter previously reported paths."""
    reference_path = garch.PROJECT / "results" / "ledger.csv"
    if reference_path.exists():
        index = ["scenario", "date", "strategy"]
        expected = pd.read_csv(reference_path).set_index(index).sort_index()
        actual = ledger[ledger.strategy.ne(MLP)].set_index(index).sort_index()
        pd.testing.assert_frame_equal(actual[expected.columns], expected, check_exact=False, rtol=1e-12, atol=1e-8)


def run(output):
    data = bt.prepare_data()
    universes = {bt.MARKETS: data, ("NQ", "CL"): prior.market_covariance(data, ("NQ", "CL"))}
    fits, predictions, candidates, calibration = {}, [], [], []
    ledgers, summaries, risks = [], [], []
    with threadpool_limits(limits=1):
        for markets, inputs in universes.items():
            universe = "/".join(markets)
            base_folds, garch_folds, mlp_folds = {}, {}, {}
            for year in garch.TEST_YEARS:
                base = prior.downside_fold(inputs, markets, year)
                garch_weights, forecast, _ = garch.garch_fold(inputs, markets, year, base, fits)
                mlp_weights, raw, q95, selected, offsets = mlp_fold(inputs, markets, year, base)
                base_folds[year], garch_folds[year], mlp_folds[year] = base, (base, garch_weights), (base, mlp_weights)
                row = inputs["calendar"].get_indexer(forecast.date)
                col = forecast.market.map({m: i for i, m in enumerate(bt.MARKETS)}).to_numpy()
                predictions.append(forecast.assign(universe=universe, mlp_raw=raw[row, col], mlp_q95=q95[row, col]))
                candidates.extend(dict(r, universe=universe) for r in selected)
                calibration.extend(dict(r, universe=universe) for r in offsets)
                print(f"Fitted MLP Q95 and controls for {universe}, test year {year}", flush=True)
            cases = ((0, .10), (1, None)) if markets == bt.MARKETS else ((2, .10),)
            for case, cap in cases:
                scenario = prior.SCENARIOS[case]
                base_ledger, base_summary, _, base_risk = prior.evaluate_scenario(inputs, markets, base_folds, cap, scenario)
                g_ledger, g_summary, g_risk = garch.evaluate_garch(inputs, markets, garch_folds, cap, scenario, base_risk)
                m_ledger, m_summary, m_risk = garch.evaluate_q95_overlay(
                    inputs, markets, mlp_folds, cap, scenario, base_risk, strategy=MLP)
                ledgers.extend([base_ledger, g_ledger, m_ledger])
                summaries.extend([base_summary, g_summary, m_summary])
                risks.extend([base_risk, g_risk, m_risk])
                print(f"Completed {scenario}", flush=True)
    ledger = pd.concat(ledgers, ignore_index=True)
    check_reference(ledger)
    forecasts = pd.concat(predictions, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    prior_risk = ledger.groupby(["scenario", "strategy"]).prior_cov_risk.mean().mul(100)
    summary = summary.merge(prior_risk.rename("test_prior_cov_risk_pct").reset_index(),
                            on=["scenario", "strategy"], validate="one_to_one")
    contributions, _ = garch.tail_attribution(ledger)
    artifacts = dict(ledger=ledger, summary=summary, forecasts=forecasts, forecast_scores=forecast_scores(forecasts),
        risk_audit=pd.concat(risks, ignore_index=True), mlp_candidates=pd.DataFrame(candidates),
        mlp_calibration_audit=pd.DataFrame(calibration), tail_attribution=contributions,
        mlp_es95_inference=garch.paired_inference(ledger, NEW_PAIRS))
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    for name, frame in artifacts.items():
        frame.to_csv(output/f"{name}.csv", index=False)
    return artifacts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=PROJECT/"results")
    run(cli.parse_args().output)
