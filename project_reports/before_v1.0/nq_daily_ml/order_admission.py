"""Stateful futures order admission for the v1.8 research ledger."""
import numpy as np


def reserve_book(actual, pending, unit):
    """Value the filled book plus unfilled increases, for each simulation."""
    actual_gross = (np.abs(actual) * unit).sum(axis=-1)
    reserved = np.where(np.isfinite(pending),
                        np.maximum(np.abs(pending) - np.abs(actual), 0.) * unit, 0.).sum(axis=-1)
    return actual_gross, reserved


def admit_targets(actual, pending, desired, unit, gross_cap, market_cap, integer=False):
    """Admit reductions without releasing headroom and prorate new increases."""
    gross, reserve = reserve_book(actual, pending, unit)
    proposed = np.isfinite(desired) & np.isfinite(unit) & (unit > 0) & ~np.isfinite(pending)
    max_qty = np.divide(market_cap, unit, out=np.zeros_like(unit), where=unit > 0)
    capped = np.minimum(np.abs(np.where(proposed, desired, 0.)), max_qty)
    increase = np.where(proposed, np.maximum(capped - np.abs(actual), 0.), 0.)
    total_increase = (increase * unit).sum(axis=-1)
    headroom = np.maximum(gross_cap - gross - reserve, 0.)
    factor = np.minimum(1., np.divide(headroom, total_increase, out=np.ones_like(headroom),
                                     where=total_increase > 0))
    qty = np.sign(desired) * (capped - increase + increase * factor[..., None])
    if integer:
        qty = np.trunc(qty)
    admitted = np.where(proposed, qty, np.nan)
    combined = np.where(proposed, admitted, pending)
    _, post_reserve = reserve_book(actual, combined, unit)
    violation = gross + post_reserve > np.maximum(gross_cap, gross + reserve) + 1e-6
    return admitted, gross, reserve, post_reserve, violation


def simulate_book(targets, quotes, fill_index, decision_units, decision_floor, gross_cap,
                  market_cap, *, liquidate, integer=False, trace=False):
    """Advance fills/cancellations, then admit orders. Simulations share dates and quotes.

    targets is [simulation, date, asset]. fill_index maps a decision to a later
    scheduled date within this run, or -1. Quote gaps never alter that mapping.
    """
    count, dates, assets = targets.shape
    actual = np.zeros((count, assets))
    pending = np.full_like(actual, np.nan)
    pending_i = np.full((count, assets), -1, dtype=np.int64)
    pending_floor = np.full_like(actual, np.nan)
    filled = np.empty_like(targets)
    filled_at = np.full(targets.shape, -1, dtype=np.int64) if trace else None
    if trace:
        live = np.full_like(targets, np.nan)
        fees_unit_floor = np.full_like(targets, np.nan)
        blocked = np.zeros(dates, dtype=int)
        audit = np.zeros((dates, 5))
    for i in range(dates):
        due = pending_i == i
        if liquidate and i == dates - 1:
            assert np.isfinite(quotes[i]).all()
            actual[:] = 0.
            if trace:
                live[:, i] = 0.
                earlier = np.where(np.isfinite(decision_floor[:i]), np.arange(i)[:, None], -1).max(axis=0)
                assert (earlier >= 0).all(), 'Terminal floor unavailable'
                fees_unit_floor[:, i] = decision_floor[earlier, np.arange(assets)]
        else:
            if trace:
                live[:, i] = np.where(due, pending, np.nan)
                fees_unit_floor[:, i] = np.where(due, pending_floor, np.nan)
            executing = due & np.isfinite(quotes[i])
            if trace:
                filled_at[:, i] = np.where(executing, i, -1)
            actual = np.where(executing, pending, actual)
        filled[:, i] = actual
        pending = np.where(due, np.nan, pending)
        pending_i = np.where(due, -1, pending_i)
        pending_floor = np.where(due, np.nan, pending_floor)
        unit = np.nan_to_num(decision_units[i], nan=0.)
        wanted = (fill_index[i] > i) & np.isfinite(targets[:, i])
        if liquidate:
            wanted &= fill_index[i] != dates - 1
        valid = np.isfinite(decision_floor[i]) & (unit > 0)
        desired = np.where(wanted & valid, targets[:, i], np.nan)
        if count == 1 and not np.isfinite(desired).any():
            accepted = np.full_like(actual, np.nan)
            gross, before = reserve_book(actual, pending, unit)
            after = before
            violation = np.zeros(count,dtype=bool)
        else:
            accepted, gross, before, after, violation = admit_targets(
                actual, pending, desired, unit, gross_cap, market_cap, integer)
        assert not violation.any(), 'Order admission increased exposure beyond protected capacity'
        new = np.isfinite(accepted) & (accepted != actual)
        pending = np.where(new, accepted, pending)
        pending_i = np.where(new, fill_index[i], pending_i)
        pending_floor = np.where(new, decision_floor[i], pending_floor)
        if trace:
            assert count == 1
            blocked[i] = np.count_nonzero(wanted & ~valid)
            audit[i] = (gross.item(), before.item(), after.item(),
                        (gross+before).item() > gross_cap + 1e-6,
                        np.count_nonzero(np.isfinite(accepted) &
                            (np.abs(accepted) < np.abs(desired) - 1e-10)))
    if trace:
        return filled[0],live[0],fees_unit_floor[0],blocked,audit
    return filled
