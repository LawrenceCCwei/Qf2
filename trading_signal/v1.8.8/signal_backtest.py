"""Walk-forward trading signals, using the shared futures execution ledger."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1] / "project_reports" / "v1.8.6"
sys.path.insert(0, str(BASE))
from separate_q95_experiment import bt, prior, empirical_es95_pct

OUT = ROOT / "results"
PURE, MOM, ML, FIXED = "Q95", "Momentum63", "ML", "Fixed"
POSITION = [f"position_{m}" for m in bt.MARKETS]


def fit_probability(data, year):
    loss, side, release, windows, masks = prior.split_masks(data, bt.MARKETS, year)
    cost = bt.COST_RATE * np.maximum(abs(data["close"][1:]) * bt.MULT, data["floor"][:-1])
    net = np.full_like(loss, np.nan)
    net[:-2] = -loss[:-2] * data["v20"][:-2] - cost[:-1] - cost[1:]
    features = np.dstack((data["features"], side))
    for stage, mask in masks.items():
        mask &= np.isfinite(net)
        assert release[np.where(mask)[0]].max() <= windows[stage][-1]
    train, valid, cal = (masks[k] for k in ("train", "validation", "forecast_calibration"))
    x = features[train][:, :7]
    mean, sd = x.mean(axis=0), x.std(axis=0)
    sd[sd == 0] = 1

    def transformed(mask):
        return bt.transform(features[mask], mean, sd)

    models = {
        "logistic": LogisticRegression(C=1, max_iter=1000),
        "tree": HistGradientBoostingClassifier(max_depth=2, max_iter=60, learning_rate=.05,
                                               early_stopping=False, random_state=bt.SEED),
    }
    scores = {}
    for name, model in models.items():
        model.fit(transformed(train), net[train] > 0)
        scores[name] = log_loss(net[valid] > 0, model.predict_proba(transformed(valid)))
    choice = min(scores, key=scores.get)
    model = models[choice]
    calibration = LogisticRegression(C=1, max_iter=1000)
    calibration.fit(model.decision_function(transformed(cal))[:, None], net[cal] > 0)
    dates = np.r_[windows["risk_matching"], windows["test"]]
    available = data["feature_ok"] & np.isfinite(side) & (side != 0)
    available &= np.isin(np.arange(len(side)), dates)[:, None]
    raw = np.full_like(net, np.nan)
    prob = raw.copy()
    inputs = transformed(available)
    raw[available] = model.predict_proba(inputs)[:, 1]
    prob[available] = calibration.predict_proba(model.decision_function(inputs)[:, None])[:, 1]
    audit = dict(year=year, model=choice, logistic_loss=scores["logistic"], tree_loss=scores["tree"],
                 slope=calibration.coef_[0, 0], intercept=calibration.intercept_[0])
    stats = []
    for stage, mask in masks.items():
        for i, market in enumerate(bt.MARKETS):
            idx = np.flatnonzero(mask[:, i])
            values = prob[idx, i]
            stats.append(dict(year=year, stage=stage, market=market, rows=len(idx),
                              last_outcome=data["calendar"][release[idx[-1]]],
                              positive_rate=(net[idx, i] > 0).mean(),
                              mean_probability=values.mean(), sd_probability=values.std()))
    return raw, prob, np.where(masks["test"], net > 0, np.nan), audit, stats


def gated_position(side, limit, held, passed):
    aligned = np.maximum(0, side * held)
    return side * np.where(passed, limit, np.minimum(aligned, limit))


def simulate(data, dates, policies, *, final=False, trace=None):
    """Policies return signed targets before notional and portfolio caps."""
    def propose(name, t, base, held):
        return policies[name](t, held)

    return bt.simulate(data, {}, strategies=tuple(policies), score_dates=dates, liquidate=final,
                       position_filter=prior.cap_filter(.10), propose_position=propose,
                       decision_trace=trace)


def summary(ledger):
    rows = []
    for name, group in ledger.groupby("strategy", sort=False):
        pnl = group.net_pnl.to_numpy() / bt.CAPITAL
        pos = group[POSITION].to_numpy()
        previous = np.vstack([np.zeros(3), pos[:-1]])
        spells = ((pos != 0) & (np.sign(pos) != np.sign(previous))).sum()
        rows.append(dict(strategy=name, net_sharpe=np.sqrt(252)*pnl.mean()/pnl.std(ddof=1)
                         if pnl.std(ddof=1) else np.nan, es95_pct=empirical_es95_pct(pnl),
                         risk_pct=100*group.prior_cov_risk.mean(), net_pct=100*pnl.sum(),
                         drawdown_pct=100*group.drawdown.max(), fills=(pos != previous).sum(),
                         holding_days=np.count_nonzero(pos)/spells if spells else np.nan,
                         cost_pct=100*group.trading_cost.sum()/bt.CAPITAL))
    return pd.DataFrame(rows).set_index("strategy")


def match_scale(data, dates, candidates, reference, prefer_large=False):
    stats = summary(simulate(data, dates, candidates))
    best = min(candidates, key=lambda k: (round(abs(stats.loc[k, "risk_pct"]-reference), 12),
                                          -k if prefer_large else k))
    return best, stats.loc[best, "risk_pct"]


def select_threshold(data, dates, signed, prob):
    pure = simulate(data, dates, {PURE: lambda t, h: signed[t]})
    held = pure[POSITION].to_numpy()
    aligned = np.maximum(0, np.sign(signed[dates])*held)
    opportunity = (abs(signed[dates]) > aligned) & data["eligible"][dates]
    assert opportunity.any()
    predicted = prob[dates]
    grid = np.unique(np.r_[0., np.nanquantile(predicted, np.arange(1, 9)/10)])
    policies = {tau: (lambda t, h, tau=tau: gated_position(
        np.sign(signed[t]), abs(signed[t]), h, prob[t] >= tau)) for tau in grid}
    stats = summary(simulate(data, dates, policies))
    stats["coverage"] = [(predicted[opportunity] >= tau).mean() for tau in stats.index]
    stats["pure_es95_pct"] = summary(pure).loc[PURE, "es95_pct"]
    stats["feasible"] = ((stats.coverage >= .30) & stats.net_sharpe.notna()
                         & (stats.es95_pct <= stats.pure_es95_pct + 1e-12))
    eligible = stats[stats.feasible].sort_values(
        ["net_sharpe", "cost_pct", "coverage"], ascending=[False, True, False], kind="stable")
    tau = eligible.index[0] if len(eligible) else np.nan
    return tau, stats.rename_axis("threshold").reset_index()


def run():
    data = bt.prepare_data()
    calendar = data["calendar"]
    test = data["test_idx"]
    base = np.zeros_like(data["close"])
    for t in np.flatnonzero(calendar.year >= 2023):
        base[t] = bt.base_position(data, t)[2]
    signed = np.zeros_like(base, dtype=int)
    fixed = np.zeros_like(base)
    passed = np.zeros_like(base, dtype=bool)
    forecasts, selections, grids, samples = [], [], [], []
    frozen = pd.read_csv(BASE / "results/forecasts.csv")
    for year in (2024, 2025, 2026):
        fold = prior.downside_fold(data, bt.MARKETS, year)
        old = frozen[(frozen.universe == "NQ/GC/CL") & (frozen.test_year == year)]
        np.testing.assert_allclose(pd.DataFrame(fold["forecasts"]).ml_q95, old.ml_q95, atol=1e-12)
        raw, prob, labels, audit, rates = fit_probability(data, year)
        samples.extend(rates)
        match, dates = fold["match"], fold["test"]
        ref = np.array([a["reference_usd"] for a in fold["audit"] if "reference_usd" in a])
        dollar = fold["calibrated_tree"] * data["v20"]
        ewma = base * fold["ewma"]
        reference = summary(simulate(data, match, {"EWMA": lambda t, h: ewma[t]})).loc["EWMA", "risk_pct"]

        def budget_target(k):
            quantity = np.minimum(abs(base), k * ref / np.maximum(dollar, 1.))
            return np.where(fold["common"], np.sign(base)*quantity, ewma)

        budgets = {k: (lambda t, h, target=budget_target(k): target[t])
                   for k in np.arange(.5, 12.1, .5)}
        scale, risk = match_scale(data, match, budgets, reference)
        continuous = budget_target(scale)
        assert np.isfinite(continuous[np.r_[match, dates]]).all()
        units = np.trunc(continuous).astype(int)
        tau, search = select_threshold(data, match, units, prob)
        grids.append(search.assign(year=year))
        gate = np.ones_like(passed) if np.isnan(tau) else prob >= tau
        matched = simulate(data, match, {ML: lambda t, h: gated_position(
            np.sign(units[t]), abs(units[t]), h, gate[t])})
        ml_risk = summary(matched).loc[ML, "risk_pct"]
        scales = {k: (lambda t, h, k=k: continuous[t]*k) for k in np.arange(21)/20}
        factor, fixed_risk = match_scale(data, match, scales, ml_risk, True)
        selections.append(dict(**audit, budget_scale=scale, threshold=tau, fallback_pure=np.isnan(tau),
                               ewma_risk_pct=reference, pure_risk_pct=risk, ml_risk_pct=ml_risk,
                               fixed_scale=factor, fixed_risk_pct=fixed_risk))
        signed[dates], fixed[dates], passed[dates] = units[dates], continuous[dates]*factor, gate[dates]
        for t in dates:
            for i, market in enumerate(bt.MARKETS):
                forecasts.append(dict(date=calendar[t].date().isoformat(), market=market,
                    label=labels[t,i], raw_probability=raw[t,i], probability=prob[t,i], threshold=tau,
                    budget_usd=scale*ref[i], q95_usd=dollar[t,i], fallback=not fold["common"][t,i],
                    base=base[t,i], K=abs(units[t,i]), ml_pass=gate[t,i],
                    eligible=data["eligible"][t,i]))
    momentum = data["features"][:,:,4] * np.sign(base) > 0
    policies = {PURE: lambda t, h: signed[t], FIXED: lambda t, h: fixed[t]}
    for name, gate in [(MOM, momentum), (ML, passed)]:
        policies[name] = lambda t, h, gate=gate: gated_position(
            np.sign(signed[t]), abs(signed[t]), h, gate[t])
    decisions = []

    def record(name, t, proposed, admitted, target):
        for i, market in enumerate(bt.MARKETS):
            decisions.append(dict(date=calendar[t].date().isoformat(), market=market, strategy=name,
                                  momentum_pass=momentum[t,i], proposed=proposed[i],
                                  admitted=admitted[i], target=target[i]))

    ledger = simulate(data, test, policies, final=True, trace=record)
    outputs = dict(summary=summary(ledger).reset_index(), ledger=ledger, forecasts=pd.DataFrame(forecasts),
                   selection=pd.DataFrame(selections), threshold_grid=pd.concat(grids),
                   sample_audit=pd.DataFrame(samples))
    return outputs, pd.DataFrame(decisions)


def audit_signals(outputs, decisions):
    ledger = outputs["ledger"].copy()
    ledger["date"] = pd.to_datetime(ledger.date).dt.strftime("%Y-%m-%d")
    forecasts = outputs["forecasts"].copy()
    forecasts["next_eligible"] = forecasts.groupby("market").eligible.shift(-1)
    frames = []
    for m in bt.MARKETS:
        frame = ledger[["date", "strategy", "position_"+m]].copy()
        frame.columns = ["date", "strategy", "held"]
        frame["market"] = m
        following = frame.groupby("strategy").shift(-1)
        frame["next_date"] = following.date
        frame["next_fill"] = following.held - frame.held
        frames.append(frame)
    keys = ["date", "market"]
    audit = decisions.merge(pd.concat(frames), on=keys+["strategy"], validate="1:1")
    audit = audit.merge(forecasts, on=keys, validate="m:1")
    assert len(audit) == len(decisions) == (len(ledger)-4)*3
    audit["order"] = audit.target - audit.held
    audit["liquidation"] = audit.next_date == ledger.date.max()
    expected = np.where(audit.liquidation, -audit.held,
                        np.where(audit.next_eligible, audit.order, 0))
    np.testing.assert_array_equal(expected, audit.next_fill)
    main = audit[(audit.strategy != FIXED) & ~audit.liquidation]
    assert (main.proposed.abs() <= main.K).all()
    wide = main.pivot(index=keys, columns="strategy",
                      values=["held", "K", "proposed", "order", "next_fill"])
    same = wide.held.nunique(axis=1).eq(1) & wide.K.nunique(axis=1).eq(1)
    common = wide[same].copy()
    flags = pd.DataFrame(index=common.index)
    for field in ("proposed", "order", "next_fill"):
        flags[field+"_diff"] = common[field].nunique(axis=1).gt(1)
        flags[field+"_ml_vs_mom"] = common[field][ML] != common[field][MOM]
    common.columns = ["_".join(k) for k in common.columns]
    outputs["decisions"] = audit
    outputs["divergence"] = common.join(flags)[flags.any(axis=1)].reset_index()
    outputs["comparison_counts"] = pd.DataFrame([dict(common=len(common), **flags.sum().to_dict())])


def diagnostics(outputs):
    df = outputs["forecasts"].dropna(subset=["label", "probability"]).copy()
    df["year"] = df.date.str[:4].astype(int)
    rates = outputs["sample_audit"].query("stage == 'forecast_calibration'").copy()
    rates["wins"] = rates.rows * rates.positive_rate
    totals = rates.groupby("year")[["wins","rows"]].sum()
    df["constant"] = df.year.map(totals.wins/totals.rows)
    rows = []
    for year, part in [("all", df), *df.groupby("year")]:
        for m, group in [("all", part), *part.groupby("market")]:
            for col in ["constant", "raw_probability", "probability"]:
                p = group[col]
                rows.append(dict(year=year, market=m, score=col, n=len(p),
                                 base_rate=group.label.mean(), mean=p.mean(), sd=p.std(),
                                 brier=((p-group.label)**2).mean(), log_loss=log_loss(group.label,p)))
    outputs["scores"] = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6,5), layout="constrained")
    bins = []
    for col, name in [("raw_probability","Raw"), ("probability","Platt")]:
        tab = df.groupby(pd.qcut(df[col], 8, duplicates="drop"), observed=True).agg(
            predicted=(col,"mean"), observed=("label","mean"), n=("label","size"))
        bins.append(tab.assign(model=name))
        ax.plot(tab.predicted, tab.observed, "o-", label=name)
    outputs["reliability"] = pd.concat(bins, ignore_index=True)
    bounds = outputs["reliability"][["predicted","observed"]].to_numpy()
    lim = (bounds.min()-.015, bounds.max()+.015)
    ax.plot(lim,lim,"--",color="gray",label="Perfect calibration")
    ax.set(xlim=lim, ylim=lim, xlabel="Mean predicted probability", ylabel="Observed win rate",
           title=f"One-contract net wins | {len(df):,} labeled market-days")
    ax.legend()
    fig.savefig(OUT/"calibration.png",dpi=160)
    plt.close(fig)


def inference(ledger):
    names = [ML, MOM, PURE, FIXED]
    r = ledger.pivot(index="date", columns="strategy", values="net_pnl")[names].to_numpy().T/bt.CAPITAL
    def differences(x):
        metrics = np.stack([np.sqrt(252)*x.mean(-1)/x.std(-1,ddof=1), empirical_es95_pct(x)])
        return metrics[:, :1] - metrics[:, 1:]
    n = r.shape[-1]
    rng = np.random.default_rng(bt.SEED)
    draws = []
    for _ in range(100):
        start = rng.integers(n, size=(100,(n+19)//20,1))
        idx = (start+np.arange(20)).reshape(100,-1)[:,:n] % n
        draws.append(differences(r[:,idx]))
    lo, hi = np.quantile(np.concatenate(draws,axis=-1), [.025,.975],axis=-1)
    point = differences(r)
    return pd.DataFrame([dict(reference=name, metric=metric, delta=point[i,j],
                              lower=lo[i,j], upper=hi[i,j])
                         for i,metric in enumerate(["net_sharpe","es95_pp"])
                         for j,name in enumerate(names[1:])])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        outputs, decisions = run()
    OUT.mkdir(exist_ok=True)
    audit_signals(outputs, decisions)
    diagnostics(outputs)
    outputs["intervals"] = inference(outputs["ledger"])
    for name, frame in outputs.items():
        frame.to_csv(OUT / f"{name}.csv", index=False)
    print(outputs["selection"].to_string(index=False))
    print(outputs["summary"].to_string(index=False))
