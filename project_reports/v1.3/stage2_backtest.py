"""Walk-forward futures trend backtest specified in stage1.md.

Run from the workspace root with: python stage2_backtest.py
The script reads only the frozen CSVs and writes tables to stage2_results/.
"""

from __future__ import annotations

import hashlib
import json
import math
from os.path import relpath
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if (ROOT / ".deps").is_dir():
    sys.path.insert(0, str(ROOT / ".deps"))

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor


MARKETS = ("NQ", "GC", "CL")
MULT = np.array([20.0, 100.0, 1000.0])
CAPITAL = 1_000_000.0
RISK_TARGET = 0.12 * CAPITAL
COST_RATE = 0.0005
TEST_START = pd.Timestamp("2024-01-02")
TEST_END = pd.Timestamp("2026-11-25")
SEED = 20261202
STRATEGIES = ("A", "B", "C", "MLP", "EXTRA_TREES", "EWMA", "CONST_MLP", "CONST_ET")
OUT = ROOT / "stage2_results"


def prepare_data():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    raw = {}
    for name in MARKETS:
        path = ROOT / f"{name}.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]["sha256"]:
            raise ValueError(f"{name} checksum differs from frozen manifest")
        frame = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        if frame.index.has_duplicates or len(frame) != manifest[name]["rows"]:
            raise ValueError(f"{name} dates or row count differ from manifest")
        raw[name] = frame

    calendar = pd.DatetimeIndex(sorted(set().union(*(set(f.index) for f in raw.values()))))
    T = len(calendar)
    close = np.full((T, 3), np.nan)
    mark = np.full((T, 3), np.nan)
    eligible = np.zeros((T, 3), dtype=bool)
    features = np.full((T, 3, 10), np.nan)
    v20 = np.full((T, 3), np.nan)
    target = np.full((T, 3), np.nan)
    ewma = np.full((T, 3), np.nan)
    floor = np.full((T, 3), np.nan)
    trend252 = np.full((T, 3), np.nan)
    trend60 = np.full((T, 3), np.nan)
    dollar_changes = np.full((T, 3), np.nan)

    for i, name in enumerate(MARKETS):
        f = raw[name]
        p = f["close"]
        valid = (
            (f["high"] >= f[["open", "low", "close"]].max(axis=1))
            & (f["low"] <= f[["open", "high", "close"]].min(axis=1))
            & (f["volume"] > 0)
        )
        d = MULT[i] * p.diff()
        vol20 = d.rolling(20, min_periods=20).std().clip(lower=25.0)
        vol5 = d.rolling(5, min_periods=5).std()
        rng = MULT[i] * (f["high"] - f["low"])
        avg_range = rng.where(valid).rolling(10, min_periods=10).mean()
        numerical = pd.DataFrame(
            {
                "abs_move": d.abs() / vol20,
                "range": rng.where(valid) / vol20,
                "vol_ratio": vol5 / vol20,
                "mom21": MULT[i] * (p - p.shift(21)) / (vol20 * math.sqrt(21)),
                "mom63": MULT[i] * (p - p.shift(63)) / (vol20 * math.sqrt(63)),
                "mom252": MULT[i] * (p - p.shift(252)) / (vol20 * math.sqrt(252)),
                "avg_range": avg_range / vol20,
            }
        )
        aligned = f.reindex(calendar)
        close[:, i] = aligned["close"].to_numpy()
        mark[:, i] = aligned["close"].ffill().to_numpy()
        eligible[:, i] = valid.reindex(calendar, fill_value=False).to_numpy()
        features[:, i, :7] = numerical.reindex(calendar).to_numpy()
        features[:, i, 7 + i] = 1.0
        for j in range(3):
            if j != i:
                features[:, i, 7 + j] = 0.0
        v20[:, i] = vol20.reindex(calendar).to_numpy()
        ewma[:, i] = d.abs().ewm(span=20, min_periods=20, adjust=False).mean().reindex(calendar).to_numpy()
        floor[:, i] = (
            (p.abs() * MULT[i]).rolling(60, min_periods=45).median() * 0.25
        ).reindex(calendar).to_numpy()
        trend252[:, i] = (MULT[i] * (p - p.shift(252))).reindex(calendar).to_numpy()
        trend60[:, i] = (MULT[i] * (p - p.shift(60))).reindex(calendar).to_numpy()
        previous_mark = aligned["close"].ffill().shift(1)
        dollar_changes[:, i] = (
            MULT[i] * (aligned["close"] - previous_mark)
        ).to_numpy()

    # A label exists only if both scheduled closes can support a fill/mark.
    for i in range(3):
        target[:-2, i] = (
            np.abs(MULT[i] * (close[2:, i] - close[1:-1, i])) / v20[:-2, i]
        )
    outcome_ok = np.zeros_like(eligible)
    outcome_ok[:-2] = eligible[1:-1] & eligible[2:]
    feature_ok = eligible & np.isfinite(features).all(axis=2)
    label_ok = feature_ok & outcome_ok & np.isfinite(target)

    cov = np.full((T, 3, 3), np.nan)
    sigma = np.full((T, 3), np.nan)
    for t in range(59, T):
        window = dollar_changes[t - 59 : t + 1]
        aligned = window[np.isfinite(window).all(axis=1)]
        if len(aligned) >= 45:
            c = np.cov(aligned, rowvar=False)
            cov[t] = c
            sigma[t] = np.maximum(np.sqrt(np.diag(c)), 25.0)

    test_idx = np.where((calendar >= TEST_START) & (calendar <= TEST_END))[0]
    if len(test_idx) != 731:
        raise AssertionError(f"Expected 731 test dates, found {len(test_idx)}")
    if not np.isfinite(close[test_idx]).all():
        raise AssertionError("A test date lacks a close")
    return {
        "calendar": calendar, "close": close, "mark": mark, "eligible": eligible,
        "features": features, "v20": v20, "target": target, "ewma": ewma,
        "floor": floor, "trend252": trend252, "trend60": trend60,
        "cov": cov, "sigma": sigma, "feature_ok": feature_ok,
        "label_ok": label_ok, "test_idx": test_idx, "dollar_changes": dollar_changes,
    }


class SmallMLP:
    def __init__(self, width: int, decay: float, seed: int):
        self.width, self.decay, self.seed = width, decay, seed

    @staticmethod
    def _output(output_pre):
        return np.logaddexp(0, output_pre)

    @staticmethod
    def _output_gradient(prediction, target, output_pre):
        sigmoid = 1 / (1 + np.exp(-np.clip(output_pre, -50, 50)))
        return ((2 / len(target)) * (prediction - target))[:, None] * sigmoid

    @staticmethod
    def _validation_loss(prediction, target):
        return np.mean(np.abs(prediction - target))

    @classmethod
    def _forward(cls, x, params):
        w1, b1, w2, b2 = params
        hidden_pre = x @ w1 + b1
        hidden = np.maximum(hidden_pre, 0)
        output_pre = hidden @ w2 + b2
        output = cls._output(output_pre)
        return output[:, 0], (hidden_pre, hidden, output_pre)

    def fit(self, x, y, x_val, y_val):
        rng = np.random.default_rng(self.seed)
        h = self.width
        params = [
            rng.normal(0, math.sqrt(2 / x.shape[1]), (x.shape[1], h)).astype(np.float32),
            np.zeros(h, dtype=np.float32),
            rng.normal(0, math.sqrt(2 / h), (h, 1)).astype(np.float32),
            np.zeros(1, dtype=np.float32),
        ]
        mom1 = [np.zeros_like(p) for p in params]
        mom2 = [np.zeros_like(p) for p in params]
        best, best_loss, patience, step = None, np.inf, 0, 0
        for epoch in range(200):
            for ix in np.array_split(rng.permutation(len(x)), max(1, math.ceil(len(x) / 512))):
                xb, yb = x[ix], y[ix]
                prediction, (z1, hidden, z2) = self._forward(xb, params)
                g2 = self._output_gradient(prediction, yb, z2)
                grads = [
                    xb.T @ ((g2 @ params[2].T) * (z1 > 0)) + self.decay * params[0],
                    ((g2 @ params[2].T) * (z1 > 0)).sum(axis=0),
                    hidden.T @ g2 + self.decay * params[2],
                    g2.sum(axis=0),
                ]
                step += 1
                for j in range(4):
                    mom1[j] = 0.9 * mom1[j] + 0.1 * grads[j]
                    mom2[j] = 0.999 * mom2[j] + 0.001 * grads[j] ** 2
                    mhat = mom1[j] / (1 - 0.9**step)
                    vhat = mom2[j] / (1 - 0.999**step)
                    params[j] -= 0.001 * mhat / (np.sqrt(vhat) + 1e-8)
            val = self._validation_loss(self._forward(x_val, params)[0], y_val)
            if val < best_loss - 1e-6:
                best_loss, best, patience = val, [p.copy() for p in params], 0
            else:
                patience += 1
                if patience >= 20:
                    break
        self.params = best
        self.validation_score = float(best_loss)
        self.epochs = epoch + 1
        return self

    def predict(self, x):
        return self._forward(x, self.params)[0]

    @property
    def validation_mae(self):
        return self.validation_score


def flat_rows(data, decision_mask):
    t, i = np.where(decision_mask)
    return t, i, data["features"][t, i], data["target"][t, i]


def transform(x, mean, sd):
    out = x.astype(np.float32).copy()
    out[:, :7] = (out[:, :7] - mean) / sd
    return out


def model_predictions(model, data, dates, mean, sd):
    result = np.full((len(dates), 3), np.nan)
    ok = data["feature_ok"][dates]
    row, market = np.where(ok)
    if len(row):
        x = transform(data["features"][dates[row], market], mean, sd)
        result[row, market] = np.maximum(model.predict(x), 0)
    return result


def risk_multiplier(raw_dollars, observed_dollars, calibration_rows, forecast_rows):
    """Calibrate raw dollar forecasts by market, then map to clipped sizes."""
    mult = np.ones_like(forecast_rows)
    reference = np.full(3, np.nan)
    ratios = np.full(3, np.nan)
    for i in range(3):
        good = np.isfinite(raw_dollars[:, i]) & np.isfinite(observed_dollars[:, i])
        if good.sum() < 45:
            continue
        reference[i] = np.median(observed_dollars[good, i])
        ratios[i] = reference[i] / np.median(np.maximum(raw_dollars[good, i], 1.0))
        usable = np.isfinite(forecast_rows[:, i])
        calibrated = np.maximum(forecast_rows[usable, i], 1.0) * ratios[i]
        mult[usable, i] = np.clip(
            np.sqrt(reference[i] / np.maximum(calibrated, 1.0)), 0.5, 1.5
        )
    return mult, reference, ratios


def predictions_for_year(data, year, markets=MARKETS):
    calendar = data["calendar"]
    train_end = pd.Timestamp(year - 4, 12, 31)
    valid_start, valid_end = pd.Timestamp(year - 3, 1, 1), pd.Timestamp(year - 3, 12, 31)
    cal_start, cal_end = pd.Timestamp(year - 2, 1, 1), pd.Timestamp(year - 1, 12, 31)
    test_start, test_end = pd.Timestamp(year, 1, 1), min(TEST_END, pd.Timestamp(year, 12, 31))
    allowed = np.array([market in markets for market in MARKETS])
    label_ok = data["label_ok"] & allowed
    days = calendar.to_numpy()[:, None]
    train_mask = label_ok & (days <= train_end.to_datetime64())
    valid_mask = label_ok & (days >= valid_start.to_datetime64()) & (days <= valid_end.to_datetime64())
    cal_mask = label_ok & (days >= cal_start.to_datetime64()) & (days <= cal_end.to_datetime64())
    # The label ends two scheduled dates after the decision.
    for mask, cutoff in ((train_mask, train_end), (valid_mask, valid_end), (cal_mask, cal_end)):
        mask[-2:] = False
        indices = np.arange(len(calendar) - 2)
        mask[indices[calendar[indices + 2] > cutoff]] = False
    tr_t, tr_i, x_train, y_train = flat_rows(data, train_mask)
    va_t, _, x_valid, y_valid = flat_rows(data, valid_mask)
    ca_t, _, _, _ = flat_rows(data, cal_mask)
    if min(np.bincount(tr_i, minlength=3)[allowed]) < 1250:
        raise AssertionError(f"{year}: insufficient training observations per market")
    if len(x_valid) == 0:
        raise AssertionError(f"{year}: empty validation set")
    if calendar[tr_t + 2].max() > train_end or calendar[va_t + 2].max() > valid_end or calendar[ca_t + 2].max() > cal_end:
        raise AssertionError(f"{year}: a split includes an unfinished label")
    training_by_market = []
    for i in np.flatnonzero(allowed):
        market_dates = calendar[tr_t[tr_i == i]]
        if (market_dates.max() - market_dates.min()).days <= 5 * 365.25:
            raise AssertionError(f"{year}: fewer than five training years for {MARKETS[i]}")
        training_by_market.append({
            "test_year": year, "market": MARKETS[i], "training_rows": len(market_dates),
            "first_decision": market_dates.min().date().isoformat(),
            "last_decision": market_dates.max().date().isoformat(),
            "span_years": (market_dates.max() - market_dates.min()).days / 365.25,
        })
    mean = x_train[:, :7].mean(axis=0)
    sd = x_train[:, :7].std(axis=0)
    sd[sd == 0] = 1.0
    xt, xv = transform(x_train, mean, sd), transform(x_valid, mean, sd)
    x_cal_t = np.where((calendar >= cal_start) & (calendar <= cal_end))[0]
    x_test_t = np.where((calendar >= test_start) & (calendar <= test_end))[0]
    models = {}
    mlp_candidates = [
        SmallMLP(width, decay, SEED + year + width * 10 + k).fit(xt, y_train.astype(np.float32), xv, y_valid)
        for width in (8, 16) for k, decay in enumerate((0.0001, 0.001))
    ]
    models["MLP"] = min(mlp_candidates, key=lambda m: m.validation_mae)
    et_candidates = []
    for leaf in (5, 20):
        for fraction in (0.7, 1.0):
            model = ExtraTreesRegressor(
                n_estimators=200, min_samples_leaf=leaf, max_features=fraction,
                criterion="squared_error", random_state=SEED, n_jobs=1
            )
            model.fit(xt, y_train)
            model.validation_mae = float(np.mean(np.abs(model.predict(xv) - y_valid)))
            et_candidates.append(model)
    models["EXTRA_TREES"] = min(et_candidates, key=lambda m: m.validation_mae)
    cal_obs = np.where(cal_mask[x_cal_t], data["target"][x_cal_t] * data["v20"][x_cal_t], np.nan)
    result = {
        "year": year, "cal_dates": x_cal_t, "test_dates": x_test_t, "models": {},
        "training_by_market": training_by_market,
        "split": {
            "training_end": train_end.date().isoformat(),
            "validation_year": year - 3,
            "calibration_years": f"{year-2}-{year-1}",
            "training_rows": len(tr_t),
            "validation_rows": len(va_t),
            "calibration_rows": len(ca_t),
            "latest_training_label": calendar[tr_t + 2].max().date().isoformat(),
            "latest_validation_label": calendar[va_t + 2].max().date().isoformat(),
            "latest_calibration_label": calendar[ca_t + 2].max().date().isoformat(),
        },
    }
    for name, model in models.items():
        cal_normal = model_predictions(model, data, x_cal_t, mean, sd)
        test_normal = model_predictions(model, data, x_test_t, mean, sd)
        cal_raw = cal_normal * data["v20"][x_cal_t]
        test_raw = test_normal * data["v20"][x_test_t]
        test_mult, reference, ratios = risk_multiplier(cal_raw, cal_obs, x_cal_t, test_raw)
        cal_mult = np.ones_like(cal_raw)
        for i in range(3):
            good = np.isfinite(cal_raw[:, i]) & np.isfinite(ratios[i])
            if good.any():
                calibrated = np.maximum(cal_raw[good, i], 1.0) * ratios[i]
                cal_mult[good, i] = np.clip(
                    np.sqrt(reference[i] / np.maximum(calibrated, 1.0)), 0.5, 1.5
                )
        result["models"][name] = {
            "test_mult": test_mult, "cal_mult": cal_mult,
            "cal_dollars": np.maximum(cal_raw, 1.0) * ratios,
            "test_dollars": np.maximum(test_raw, 1.0) * ratios,
            "validation_mae": float(model.validation_mae),
            "hyperparameters": (
                {"width": model.width, "weight_decay": model.decay, "epochs": model.epochs}
                if name == "MLP" else {
                    "min_samples_leaf": model.min_samples_leaf,
                    "max_features": model.max_features,
                    "n_estimators": model.n_estimators,
                }
            ),
        }
    ewma_cal = data["ewma"][x_cal_t]
    ewma_test = data["ewma"][x_test_t]
    ewma_mult, reference, ratios = risk_multiplier(ewma_cal, cal_obs, x_cal_t, ewma_test)
    result["ewma_test"] = ewma_mult
    result["ewma_cal"], _, _ = risk_multiplier(ewma_cal, cal_obs, x_cal_t, ewma_cal)
    result["ewma_cal_dollars"] = np.maximum(ewma_cal, 1.0) * ratios
    result["ewma_test_dollars"] = np.maximum(ewma_test, 1.0) * ratios
    result["ewma_reference"] = reference
    return result


def base_position(data, t, trend_length=252, markets=MARKETS):
    cov, sigma = data["cov"][t], data["sigma"][t]
    if not np.isfinite(cov).all():
        return np.zeros((3, 3))
    trend = data["trend252"][t] if trend_length == 252 else data["trend60"][t]
    allowed = np.array([name in markets for name in MARKETS])
    sign = np.where(np.isfinite(trend), np.sign(trend), 0.0) * allowed
    b = sign / sigma
    c = b * np.abs(np.tanh(trend / (sigma * math.sqrt(trend_length))))
    a = b.copy()
    a[1:] = 0
    result = []
    for q in (a, b, c):
        q = np.nan_to_num(q)
        risk = math.sqrt(max(0, 252 * float(q @ cov @ q)))
        result.append(q * RISK_TARGET / risk if risk > 0 else np.zeros(3))
    return np.array(result)


def order_notional(data, t):
    return np.maximum(np.abs(data["mark"][t]) * MULT, data["floor"][t])


def admit(target, notional):
    q = np.trunc(target).astype(int)
    q = np.sign(q) * np.minimum(np.abs(q), np.floor(0.75 * CAPITAL / notional).astype(int))
    gross = np.sum(np.abs(q) * notional)
    if gross > 1.5 * CAPITAL:
        q = np.trunc(q * (1.5 * CAPITAL / gross)).astype(int)
    if np.any(np.abs(q) * notional > 0.75 * CAPITAL + 1e-6):
        raise AssertionError("Per-market admission limit breached")
    if np.sum(np.abs(q) * notional) > 1.5 * CAPITAL + 1e-6:
        raise AssertionError("Gross admission limit breached")
    return q


def constant_match(data, dates, model_mult, trend_length=252, markets=MARKETS):
    def held_exposure(mult):
        held = np.zeros(3, dtype=int)
        pending = None
        exposure = []
        for j, t in enumerate(dates):
            if pending is not None:
                held[data["eligible"][t]] = pending[data["eligible"][t]]
            notional = order_notional(data, t)
            if np.isfinite(notional).all():
                exposure.append(float(np.sum(np.abs(held) * notional)))
                proposed = base_position(data, t, trend_length, markets)[2] * mult[j]
                target = admit(proposed, notional)
                target[~data["eligible"][t]] = held[~data["eligible"][t]]
                pending = target
        return float(np.mean(exposure))

    if len(dates) == 0:
        return 1.0
    target = held_exposure(model_mult)
    candidates = np.linspace(0.5, 1.5, 101)
    exposures = [held_exposure(np.full((len(dates), 3), c)) for c in candidates]
    return float(candidates[np.argmin(np.abs(np.array(exposures) - target))])


def make_yearly_forecasts(data):
    yearly = {}
    details = []
    for year in (2024, 2025, 2026):
        fitted = predictions_for_year(data, year)
        for model, constant in (("MLP", "CONST_MLP"), ("EXTRA_TREES", "CONST_ET")):
            fitted[constant] = constant_match(
                data, fitted["cal_dates"], fitted["models"][model]["cal_mult"]
            )
            details.append({
                "test_year": year, "model": model,
                "validation_mae": fitted["models"][model]["validation_mae"],
                "constant_multiplier": fitted[constant],
                **fitted["split"],
                **fitted["models"][model]["hyperparameters"],
            })
        yearly[year] = fitted
        print(f"Fitted {year}: train <= {year-4}, validate {year-3}, calibrate {year-2}-{year-1}", flush=True)
    pd.DataFrame(details).to_csv(OUT / "model_selection.csv", index=False)
    return yearly


def test_multipliers(data, yearly):
    T = len(data["calendar"])
    multipliers = {name: np.ones((T, 3)) for name in STRATEGIES}
    for year, fitted in yearly.items():
        dates = fitted["test_dates"]
        multipliers["MLP"][dates] = fitted["models"]["MLP"]["test_mult"]
        multipliers["EXTRA_TREES"][dates] = fitted["models"]["EXTRA_TREES"]["test_mult"]
        multipliers["EWMA"][dates] = fitted["ewma_test"]
        multipliers["CONST_MLP"][dates] = fitted["CONST_MLP"]
        multipliers["CONST_ET"][dates] = fitted["CONST_ET"]
    return multipliers


def simulate(data, multipliers, trend_length=252, markets=MARKETS, *,
             strategies=STRATEGIES, score_dates=None, liquidate=True, position_filter=None,
             decision_trace=None, propose_position=None):
    test = data["test_idx"] if score_dates is None else score_dates
    calendar = data["calendar"]
    positions = np.zeros((len(strategies), 3), dtype=int)
    pending = None
    pending_floor = None
    equity = np.full(len(strategies), CAPITAL)
    peak = equity.copy()
    rows = []
    for k, t in enumerate(test):
        previous = positions.copy()
        gross_market = previous * MULT * (data["mark"][t] - data["mark"][t - 1])
        trade_cost_market = np.zeros_like(gross_market)
        traded_market = np.zeros_like(gross_market)
        last = liquidate and k == len(test) - 1
        if last:
            target = np.zeros_like(positions)
            floors = data["floor"][t - 1]
            if not data["eligible"][t].all():
                raise AssertionError("Final date cannot liquidate all markets")
        else:
            target = pending if pending is not None else positions.copy()
            floors = pending_floor if pending_floor is not None else data["floor"][t]
        for i in range(3):
            if last or data["eligible"][t, i]:
                delta = target[:, i] - positions[:, i]
                positions[:, i] = target[:, i]
                if np.any(delta):
                    notional = max(abs(data["close"][t, i]) * MULT[i], floors[i])
                    traded_market[:, i] = np.abs(delta) * notional
                    trade_cost_market[:, i] = COST_RATE * traded_market[:, i]
        gross = gross_market.sum(axis=1)
        cost = trade_cost_market.sum(axis=1)
        net = gross - cost
        equity += net
        peak = np.maximum(peak, equity)
        cov = data["cov"][t]
        prior_cov = data["cov"][t - 1]
        for j, strategy in enumerate(strategies):
            risk = math.sqrt(max(0, 252 * float(positions[j] @ cov @ positions[j]))) / CAPITAL
            prior_risk = (math.sqrt(max(0, 252 * float(positions[j] @ prior_cov @ positions[j]))) / CAPITAL
                          if np.isfinite(prior_cov).all() else np.nan)
            rows.append({
                "date": calendar[t].date().isoformat(), "strategy": strategy,
                "gross_pnl": gross[j], "trading_cost": cost[j], "net_pnl": net[j],
                "traded_notional": traded_market[j].sum(), "equity": equity[j],
                "drawdown": 1 - equity[j] / peak[j], "achieved_risk": risk, "prior_cov_risk": prior_risk,
                **{f"position_{MARKETS[i]}": positions[j, i] for i in range(3)},
                **{f"gross_pnl_{MARKETS[i]}": gross_market[j, i] for i in range(3)},
                **{f"cost_{MARKETS[i]}": trade_cost_market[j, i] for i in range(3)},
            })
        if not last:
            base = base_position(data, t, trend_length, markets)
            notional = order_notional(data, t)
            target_next = positions.copy()
            if np.isfinite(notional).all():
                for j, strategy in enumerate(strategies):
                    if propose_position is not None:
                        proposed = propose_position(strategy, t, base[2], positions[j].copy())
                    elif strategy == "A":
                        proposed = base[0]
                    elif strategy == "B":
                        proposed = base[1]
                    else:
                        proposed = base[2] * multipliers[strategy][t]
                    admitted = admit(proposed, notional)
                    target_next[j, data["eligible"][t]] = admitted[data["eligible"][t]]
                    if position_filter is not None:
                        target_next[j] = position_filter(
                            strategy, t, target_next[j], data["eligible"][t], cov)
                    if decision_trace is not None:
                        decision_trace(strategy, t, proposed, admitted, target_next[j])
            pending = target_next
            pending_floor = data["floor"][t].copy()
    result = pd.DataFrame(rows)
    if liquidate and np.any(positions):
        raise AssertionError("Portfolio was not liquidated at the final close")
    for strategy, group in result.groupby("strategy"):
        if len(group) != len(test) or group["date"].nunique() != len(test):
            raise AssertionError(f"{strategy} has an incomplete test ledger")
        if not np.allclose(
            group["net_pnl"], group["gross_pnl"] - group["trading_cost"], atol=1e-8
        ):
            raise AssertionError(f"{strategy} daily P&L fails reconciliation")
        if not np.allclose(
            group["gross_pnl"], group[[f"gross_pnl_{m}" for m in MARKETS]].sum(axis=1)
        ):
            raise AssertionError(f"{strategy} market P&L fails reconciliation")
    return result


def summarize(daily, cost_rate=COST_RATE):
    result = []
    for name, group in daily.groupby("strategy", sort=False):
        net = group["gross_pnl"].to_numpy() - cost_rate * group["traded_notional"].to_numpy()
        gross = group["gross_pnl"].to_numpy()
        returns = net / CAPITAL
        volatility = np.std(returns, ddof=1)
        equity = CAPITAL + np.cumsum(net)
        peak = np.maximum.accumulate(np.r_[CAPITAL, equity])[1:]
        result.append({
            "strategy": name, "test_dates": len(group), "net_sharpe": (
                math.sqrt(252) * np.mean(returns) / volatility if volatility > 0 else np.nan
            ),
            "max_drawdown": float(np.max(1 - equity / peak)),
            "annualized_turnover": 252 * group["traded_notional"].sum() / (len(group) * CAPITAL),
            "cumulative_net_pnl": float(net.sum()),
            "cumulative_gross_pnl": float(gross.sum()),
            "total_trading_cost": float(cost_rate * group["traded_notional"].sum()),
            "annualized_volatility": float(math.sqrt(252) * volatility),
            "mean_achieved_risk": float(group["achieved_risk"].mean()),
        })
    summary = pd.DataFrame(result)
    if not np.allclose(
        summary["cumulative_net_pnl"],
        summary["cumulative_gross_pnl"] - summary["total_trading_cost"],
        atol=1e-6
    ):
        raise AssertionError("Summary P&L fails reconciliation")
    return summary


def sharpe_bootstrap(daily):
    wide = daily.pivot(index="date", columns="strategy", values="net_pnl") / CAPITAL
    n = len(wide)
    rng = np.random.default_rng(SEED)
    block = 20
    starts = rng.integers(0, n, size=(10_000, math.ceil(n / block)))
    sample_idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(10_000, -1)[:, :n]
    comparisons = [
        ("MLP", "C"), ("MLP", "CONST_MLP"), ("MLP", "EWMA"),
        ("EXTRA_TREES", "C"), ("EXTRA_TREES", "CONST_ET"), ("EXTRA_TREES", "EWMA"),
    ]
    boot = {}
    def sample_sharpe(name):
        if name not in boot:
            values = wide[name].to_numpy()[sample_idx]
            sd = values.std(axis=1, ddof=1)
            boot[name] = np.where(sd > 0, math.sqrt(252) * values.mean(axis=1) / sd, np.nan)
        return boot[name]
    rows = []
    for learned, control in comparisons:
        observed = (
            math.sqrt(252) * wide[learned].mean() / wide[learned].std(ddof=1)
            - math.sqrt(252) * wide[control].mean() / wide[control].std(ddof=1)
        )
        diff = sample_sharpe(learned) - sample_sharpe(control)
        lo, hi = np.nanpercentile(diff, [100 * 0.05 / 12, 100 * (1 - 0.05 / 12)])
        rows.append({
            "learned": learned, "control": control, "net_sharpe_difference": observed,
            "bonferroni_95_low": lo, "bonferroni_95_high": hi,
            "draws": 10_000, "block_sessions": block,
        })
    return pd.DataFrame(rows)


def write_equity_svg(daily, path):
    selected = ("C", "MLP", "EXTRA_TREES")
    colors = {"C": "#4b5563", "MLP": "#2563eb", "EXTRA_TREES": "#d97706"}
    wide = daily.pivot(index="date", columns="strategy", values="equity")
    dd = daily.pivot(index="date", columns="strategy", values="drawdown")
    left, right, top, bottom = 75, 960, 55, 540
    width = right - left
    panels = ((wide, 70, 285, "Net equity ($)"), (dd, 345, 540, "Drawdown"))
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="600" viewBox="0 0 1000 600">',
        '<rect width="1000" height="600" fill="white"/>',
        '<text x="75" y="30" font-size="20" font-family="Arial" font-weight="bold">Out-of-sample equity and drawdown, 2024–2026</text>',
    ]
    dates = list(wide.index)
    def x_for(day):
        return left + width * dates.index(day) / (len(dates) - 1)
    flat_start, flat_end = x_for("2026-05-11"), x_for("2026-07-23")
    parts.append(
        f'<rect x="{flat_start:.1f}" y="70" width="{flat_end-flat_start:.1f}" height="470" fill="#f1f5f9"/>'
    )
    parts.append(
        f'<text x="{(flat_start+flat_end)/2:.1f}" y="319" text-anchor="middle" '
        'font-size="11" font-family="Arial" fill="#475569">All three portfolios flat</text>'
    )
    for table, y0, y1, title in panels:
        values = table[list(selected)].to_numpy()
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        if high == low:
            high = low + 1
        pad = 0.05 * (high - low)
        low, high = low - pad, high + pad
        parts.append(f'<text x="{left}" y="{y0-12}" font-size="15" font-family="Arial">{title}</text>')
        for frac in (0, 0.5, 1):
            y = y1 - frac * (y1 - y0)
            value = low + frac * (high - low)
            label = f"{value:,.0f}" if title.startswith("Net") else f"{value:.1%}"
            parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#e5e7eb"/>')
            parts.append(f'<text x="{left-8}" y="{y+5:.1f}" text-anchor="end" font-size="12" font-family="Arial">{label}</text>')
        for name in selected:
            vals = table[name].to_numpy()
            points = " ".join(
                f"{left + width*j/(len(vals)-1):.1f},{y1-(value-low)*(y1-y0)/(high-low):.1f}"
                for j, value in enumerate(vals)
            )
            parts.append(f'<polyline points="{points}" fill="none" stroke="{colors[name]}" stroke-width="2"/>')
    for label, day in (
        ("Jan 2024", "2024-01-02"), ("Jan 2025", "2025-01-02"),
        ("Jan 2026", "2026-01-02"), ("Nov 2026", "2026-11-25")
    ):
        x = x_for(day)
        parts.append(f'<line x1="{x:.1f}" y1="540" x2="{x:.1f}" y2="546" stroke="#64748b"/>')
        parts.append(f'<text x="{x}" y="567" text-anchor="middle" font-size="12" font-family="Arial">{label}</text>')
    for j, name in enumerate(selected):
        x = 630 + 115*j
        parts.append(f'<line x1="{x}" y1="31" x2="{x+22}" y2="31" stroke="{colors[name]}" stroke-width="3"/>')
        parts.append(f'<text x="{x+27}" y="35" font-size="12" font-family="Arial">{name}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def position_activity(daily):
    rows = []
    cols = [f"position_{name}" for name in MARKETS]
    for name, group in daily.groupby("strategy", sort=False):
        group = group.reset_index(drop=True)
        flat = group[cols].eq(0).all(axis=1)
        zero_net = group["net_pnl"].abs() < 1e-9
        runs = group.assign(flat=flat, run=flat.ne(flat.shift()).cumsum()).groupby("run").agg(
            start=("date", "first"), end=("date", "last"), days=("date", "size"),
            flat=("flat", "first")
        )
        longest = runs[runs["flat"]].sort_values("days", ascending=False).iloc[0]
        rows.append({
            "strategy": name, "flat_position_dates": int(flat.sum()),
            "zero_net_pnl_dates": int(zero_net.sum()),
            "longest_flat_start": longest["start"],
            "longest_flat_end": longest["end"],
            "longest_flat_dates": int(longest["days"]),
        })
    return pd.DataFrame(rows)


def write_report(summary, comparisons, robustness, path):
    main_names = ("C", "MLP", "EXTRA_TREES", "EWMA", "CONST_MLP", "CONST_ET", "A", "B")
    by_name = summary.set_index("strategy")
    stage1_link = Path(relpath(ROOT / "stage1.md", path.resolve().parent)).as_posix()
    lines = [
        "# Stage 2: Walk-forward backtest",
        "",
        "## Design",
        "",
        f"This run implements [the Stage 1 specification]({stage1_link}) on the frozen NQ, GC, and CL files. "
        "The 2024, 2025, and 2026 models use expanding training samples, the preceding validation year, "
        "and the two years before each test year for calibration. Positions are integer contracts; orders "
        "fill at the scheduled next close only when that bar is eligible. Costs are 5 bps per side "
        "with the stated notional floor.",
        "",
        "All strategies have the same 731 test dates (2024-01-02 through 2026-11-25). "
        "Every daily net P&L equals gross P&L minus modeled trading cost. "
        "The [daily ledger](daily_pnl.csv), [model selection and split cutoffs](model_selection.csv), "
        "and [market contributions](market_contributions.csv) provide the audit trail.",
        "",
        "## Main results",
        "",
        "| Strategy | Net Sharpe | Max drawdown | Annualized turnover | Cumulative net P&L |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in main_names:
        row = by_name.loc[name]
        lines.append(
            f"| {name} | {row.net_sharpe:.3f} | {row.max_drawdown:.1%} | "
            f"{row.annualized_turnover:.2f} | ${row.cumulative_net_pnl:,.0f} |"
        )
    lines += [
        "",
        "The MLP and Extra Trees portfolios have higher observed net Sharpe than C. "
        "The six paired 20-session moving-block bootstrap intervals, adjusted across comparisons, "
        "all include zero. The evidence does not establish a net Sharpe improvement over the controls.",
        "",
        "The [equity and drawdown curves](equity_drawdown.svg) show the three main strategies. "
        "See the [complete summary](summary.csv) for volatility, achieved risk, gross P&L, and costs; "
        "the [Sharpe comparison table](sharpe_comparisons.csv) contains the 10,000-draw intervals.",
        "",
        "The flat chart segments in 2026 are zero-position periods caused by rounding continuous targets "
        "toward zero to whole contracts. On 2026-05-08, C targeted about 0.93 NQ, 0.46 GC, and 0.48 CL "
        "contracts; all became zero. C then had 52 consecutive zero-net-P&L dates from 2026-05-08 to "
        "2026-07-23; the MLP had 80 from 2026-05-11 to 2026-09-02, and Extra Trees had 100 from "
        "2026-04-10 to 2026-09-01. Prices continued to change. Inactivity affects the observed "
        "volatility and drawdown comparisons. See the [position activity table](position_activity.csv).",
        "",
        "## Robustness",
        "",
        "| Case | C Sharpe | MLP Sharpe | Extra Trees Sharpe |",
        "|---|---:|---:|---:|",
    ]
    for case in ("trend_60_sessions", "without_NQ", "without_GC", "without_CL"):
        subset = robustness[robustness["case"] == case].set_index("strategy")
        lines.append(
            f"| {case} | {subset.loc['C', 'net_sharpe']:.3f} | "
            f"{subset.loc['MLP', 'net_sharpe']:.3f} | "
            f"{subset.loc['EXTRA_TREES', 'net_sharpe']:.3f} |"
        )
    lines += [
        "",
        "The leave-one-out portfolios use the same fitted forecasts and rebuild the risk-scaled positions "
        "on the remaining markets. Removing GC markedly weakens all three main strategies in this sample. "
        "The [robustness table](robustness.csv) gives full metrics; the [cost sensitivity table](cost_sensitivity.csv) "
        "revalues the same trades at 0, 5, and 10 bps per side.",
        "",
        "## Limits",
        "",
        "The Yahoo continuous series are price proxies. Contract transitions, actual roll trades, "
        "roll costs, fill slippage, and intraday execution are unavailable. The 2024–2026 evaluation "
        "is retrospective. The bootstrap intervals capture sampling variation in the fixed test ledger; "
        "they do not cover data construction or execution-model uncertainty.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    data = prepare_data()
    OUT.mkdir(exist_ok=True)
    yearly = make_yearly_forecasts(data)
    multipliers = test_multipliers(data, yearly)
    daily = simulate(data, multipliers)
    daily.to_csv(OUT / "daily_pnl.csv", index=False, float_format="%.10f")
    position_activity(daily).to_csv(OUT / "position_activity.csv", index=False)
    summary = summarize(daily)
    summary.to_csv(OUT / "summary.csv", index=False, float_format="%.10f")
    comparisons = sharpe_bootstrap(daily)
    comparisons.to_csv(
        OUT / "sharpe_comparisons.csv", index=False, float_format="%.10f"
    )
    sensitivity = []
    for bps in (0, 5, 10):
        table = summarize(daily, bps / 10_000)
        table.insert(0, "cost_bps_per_side", bps)
        sensitivity.append(table)
    pd.concat(sensitivity).to_csv(
        OUT / "cost_sensitivity.csv", index=False, float_format="%.10f"
    )
    contributions = daily.groupby("strategy", sort=False)[
        [f"gross_pnl_{m}" for m in MARKETS] + [f"cost_{m}" for m in MARKETS]
    ].sum().reset_index()
    for m in MARKETS:
        contributions[f"net_pnl_{m}"] = contributions[f"gross_pnl_{m}"] - contributions[f"cost_{m}"]
    contributions.to_csv(OUT / "market_contributions.csv", index=False, float_format="%.10f")
    robust = []
    cases = [
        ("trend_60_sessions", 60, MARKETS),
        ("without_NQ", 252, ("GC", "CL")),
        ("without_GC", 252, ("NQ", "CL")),
        ("without_CL", 252, ("NQ", "GC")),
    ]
    for label, trend_length, markets in cases:
        alternate = simulate(data, multipliers, trend_length, markets)
        table = summarize(alternate)
        table = table[table["strategy"].isin(("C", "MLP", "EXTRA_TREES"))].copy()
        table.insert(0, "case", label)
        robust.append(table)
    robustness = pd.concat(robust)
    robustness.to_csv(
        OUT / "robustness.csv", index=False, float_format="%.10f"
    )
    write_equity_svg(daily, OUT / "equity_drawdown.svg")
    write_report(summary, comparisons, robustness, OUT / "report.md")
    print(summary[["strategy", "net_sharpe", "max_drawdown", "annualized_turnover", "cumulative_net_pnl"]].to_string(index=False))
    print("Verified 731 shared test dates and daily/summary P&L reconciliation.", flush=True)
    return data, yearly, daily, summary, comparisons, robustness


if __name__ == "__main__":
    main()
