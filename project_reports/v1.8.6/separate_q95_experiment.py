"""Compare a single trend feature and a linear Q95 model in separate ablations."""
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_pinball_loss
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v1.8.4"))
import garch_feature_experiment as shared

garch, prior, bt = shared.garch, shared.prior, shared.bt
TREE_FEATURE = "Tree Q95 + 63-day trend efficiency"
LINEAR = "Linear Q95, original 11 features"
ALPHAS = (.001, .01)


def empirical_es95_pct(returns):
    """Integrate the empirical worst 5% of returns, expressed as a positive loss in percent."""
    tail_count = returns.shape[-1] / 20
    whole = int(tail_count)
    fraction = tail_count - whole
    partitioned = np.partition(returns, whole, axis=-1)
    tail_sum = partitioned[..., :whole].sum(axis=-1) + fraction * partitioned[..., whole]
    return -100 * tail_sum / tail_count


def trend_efficiency(moves, direction):
    values = np.full_like(moves, np.nan)
    for i in range(moves.shape[1]):
        rows = np.flatnonzero(np.isfinite(moves[:, i]))
        series = pd.Series(moves[rows, i])
        path = series.abs().rolling(63).sum()
        net = series.rolling(63).sum()
        efficiency = (net / path.where(path.ne(0))).mask(path.eq(0), 0)
        values[rows, i] = direction[rows, i] * efficiency.to_numpy()
    return values


def run():
    frozen = ROOT.parent / "v1.8.4" / "results"
    anchor = pd.read_csv(shared.BASE_RESULTS / "risk_audit.csv")
    baseline = pd.read_csv(frozen / "summary.csv").query("strategy == @prior.MODEL")
    old_ledger = pd.read_csv(frozen / "ledger.csv").query("strategy == @prior.MODEL")
    old_forecasts = pd.read_csv(frozen / "forecasts.csv", parse_dates=["date"])
    data = bt.prepare_data()
    direction = np.sign(data["trend252"])
    feature = trend_efficiency(data["dollar_changes"], direction)
    assert np.nanmax(np.abs(feature)) <= 1 + 1e-12
    end = data["calendar"].get_loc(bt.TEST_START) + 1
    np.testing.assert_allclose(feature[:end], trend_efficiency(data["dollar_changes"][:end], direction[:end]))

    no_gold = ("NQ", "CL")
    universe_data = ((bt.MARKETS, data, ((0, .10), (1, None))),
                     (no_gold, prior.market_covariance(data, no_gold), ((2, .10),)))
    ledgers, summaries = [old_ledger], [baseline]
    risk_audits, fit_audits, forecasts, scores = [], [], [], []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for markets, inputs, scenarios in universe_data:
            universe = "/".join(markets)
            folds = {TREE_FEATURE: {}, LINEAR: {}}
            for year in garch.TEST_YEARS:
                base = prior.downside_fold(inputs, markets, year)
                original = pd.DataFrame(base["forecasts"])
                old = old_forecasts.loc[old_forecasts.universe.eq(universe) & old_forecasts.test_year.eq(year)]
                assert original[["date", "market"]].equals(old[["date", "market"]].reset_index(drop=True))
                np.testing.assert_allclose(original[["ml_q95", "actual_loss"]],
                                           old[["ml_q95", "actual_loss"]], rtol=1e-12, atol=1e-12)
                weights, tree, tree_audit = shared.fit_fold(inputs, markets, year, base, feature)
                linear_weights, linear, linear_audit = shared.fit_fold(
                    inputs, markets, year, base, None, linear_alphas=ALPHAS)
                assert all(np.array_equal(np.isfinite(w), base["common"]) for w in (weights, linear_weights))
                folds[TREE_FEATURE][year] = base, weights
                folds[LINEAR][year] = base, linear_weights
                original = original.assign(universe=universe, trend_efficiency=tree.garch_vol_ratio,
                                           tree_feature_q95=tree.feature_q95, linear_q95=linear.feature_q95)
                forecasts.append(original)
                for name, rows in ((TREE_FEATURE, tree_audit), (LINEAR, linear_audit)):
                    fit_audits.extend(dict(row, universe=universe, strategy=name) for row in rows)
                paired = original.loc[original.pair_available & original.actual_loss.notna()]
                for name, column in ((prior.MODEL, "ml_q95"), (TREE_FEATURE, "tree_feature_q95"), (LINEAR, "linear_q95")):
                    prediction = paired[column]
                    scores.append(dict(universe=universe, test_year=year, strategy=name, rows=len(paired),
                        pinball=mean_pinball_loss(paired.actual_loss, prediction, alpha=prior.TAU),
                        exceedances=int(paired.actual_loss.gt(prediction).sum())))
                print(f"Fit {universe} {year}", flush=True)

            for index, cap in scenarios:
                scenario = prior.SCENARIOS[index]
                reference = anchor[anchor.scenario.eq(scenario)]
                for name, model_folds in folds.items():
                    ledger, summary, risk = garch.evaluate_q95_overlay(
                        inputs, markets, model_folds, cap, scenario, reference, strategy=name)
                    summary["test_prior_cov_risk_pct"] = 100 * ledger.prior_cov_risk.mean()
                    ledgers.append(ledger)
                    summaries.append(summary)
                    risk_audits.append(risk)
                    print(f"Completed {scenario}: {name}", flush=True)

    ledger = pd.concat(ledgers, ignore_index=True)
    paired_pnl = ledger.pivot(index="date", columns=["scenario", "strategy"], values="net_pnl")
    assert paired_pnl.shape == (731, 9) and np.isfinite(paired_pnl).all().all()
    pairs = ((TREE_FEATURE, prior.MODEL), (LINEAR, prior.MODEL))
    summary = pd.concat(summaries, ignore_index=True)
    es95 = (ledger.groupby(["scenario", "strategy"]).net_pnl
            .apply(lambda pnl: empirical_es95_pct(pnl.to_numpy() / bt.CAPITAL))
            .rename("es95_pct"))
    summary = summary.drop(columns="es95_pct").join(es95, on=["scenario", "strategy"])
    summary["cumulative_net_pnl_pct"] = summary.cumulative_net_pnl / bt.CAPITAL * 100
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    artifacts = {
        "ledger": ledger, "summary": summary,
        "forecast_scores": pd.DataFrame(scores), "forecasts": pd.concat(forecasts, ignore_index=True),
        "risk_audit": pd.concat(risk_audits, ignore_index=True), "fit_audit": pd.DataFrame(fit_audits),
        "es95_inference": garch.paired_inference(ledger, pairs, tail_metric=empirical_es95_pct),
    }
    for name, frame in artifacts.items():
        frame.to_csv(output / f"{name}.csv", index=False)


if __name__ == "__main__":
    run()
