"""Backtest two additional daily features one at a time against the original Q95 tree."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_pinball_loss
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v1.8.4"))
import garch_feature_experiment as shared

garch, prior, bt = shared.garch, shared.prior, shared.bt
ADVERSE = "20-day adverse variance share"
REVERSAL = "5-day adverse move"
FEATURES = (ADVERSE, REVERSAL)


def daily_features(data, direction):
    features = {name: np.full_like(data["v20"], np.nan) for name in FEATURES}
    for i in range(len(bt.MARKETS)):
        rows = np.flatnonzero(np.isfinite(data["dollar_changes"][:, i]))
        moves = pd.Series(data["dollar_changes"][rows, i])
        side = direction[rows, i]
        total = moves.pow(2).rolling(20).sum().replace(0., np.nan)
        up_share = moves.clip(lower=0).pow(2).rolling(20).sum() / total
        down_share = moves.clip(upper=0).pow(2).rolling(20).sum() / total
        features[ADVERSE][rows, i] = np.where(side > 0, down_share, up_share)
        features[REVERSAL][rows, i] = -side * moves.rolling(5).sum() / (data["v20"][rows, i] * np.sqrt(5))
    return features


def run():
    frozen = ROOT.parent / "v1.8.4" / "results"
    baseline = pd.read_csv(frozen / "summary.csv").query("strategy == @prior.MODEL")
    old_ledger = pd.read_csv(frozen / "ledger.csv").query("strategy == @prior.MODEL")
    anchor = pd.read_csv(shared.BASE_RESULTS / "risk_audit.csv")
    data = bt.prepare_data()
    no_gold = ("NQ", "CL")
    universe_data = ((bt.MARKETS, data, ((0, .10), (1, None))),
                     (no_gold, prior.market_covariance(data, no_gold), ((2, .10),)))
    ledgers, summaries, risk_audits, fit_audits, scores = [old_ledger], [baseline], [], [], []
    with threadpool_limits(limits=1):
        for markets, inputs, scenarios in universe_data:
            universe = "/".join(markets)
            folds = {name: {} for name in FEATURES}
            for year in garch.TEST_YEARS:
                base = prior.downside_fold(inputs, markets, year)
                _, direction, *_ = prior.split_masks(inputs, markets, year)
                forecasts = pd.DataFrame(base["forecasts"])
                for name, values in daily_features(inputs, direction).items():
                    weight, forecast, audit = shared.fit_fold(inputs, markets, year, base, values)
                    assert forecasts[["date", "market", "actual_loss"]].equals(
                        forecast[["date", "market", "actual_loss"]])
                    forecasts[name] = forecast.feature_q95
                    folds[name][year] = base, weight
                    fit_audits.extend(dict(row, universe=universe, strategy=name) for row in audit)
                paired = forecasts.loc[forecasts.pair_available & forecasts.actual_loss.notna()]
                for name in (prior.MODEL, *FEATURES):
                    prediction = paired["ml_q95" if name == prior.MODEL else name]
                    scores.append(dict(universe=universe, test_year=year, strategy=name, rows=len(paired),
                        pinball=mean_pinball_loss(paired.actual_loss, prediction, alpha=prior.TAU),
                        exceedances=int(paired.actual_loss.gt(prediction).sum())))
                print(f"Fit {universe} {year}", flush=True)
            for index, cap in scenarios:
                scenario = prior.SCENARIOS[index]
                reference = anchor[anchor.scenario.eq(scenario)]
                for name, feature_folds in folds.items():
                    ledger, summary, risk = garch.evaluate_q95_overlay(
                        inputs, markets, feature_folds, cap, scenario, reference, strategy=name)
                    summary["test_prior_cov_risk_pct"] = 100 * ledger.prior_cov_risk.mean()
                    ledgers.append(ledger)
                    summaries.append(summary)
                    risk_audits.append(risk)
                    print(f"Completed {scenario}: {name}", flush=True)
    ledger = pd.concat(ledgers, ignore_index=True)
    pairs = tuple((name, prior.MODEL) for name in FEATURES)
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    artifacts = {
        "ledger": ledger, "summary": pd.concat(summaries, ignore_index=True),
        "risk_audit": pd.concat(risk_audits, ignore_index=True),
        "feature_fit_audit": pd.DataFrame(fit_audits), "forecast_scores": pd.DataFrame(scores),
        "es95_inference": garch.paired_inference(ledger, pairs),
    }
    for name, frame in artifacts.items():
        frame.to_csv(output / f"{name}.csv", index=False)


if __name__ == "__main__":
    run()
