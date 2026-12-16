"""Collateral in USD. Distinguish current funding from post-default replacement."""

from __future__ import annotations

import numpy as np

from xva_core.domain import CSA

from .grid import Array, Grid, call_times


def target(mtm: Array, threshold: float) -> Array:
    """Signed USD balance from the bank's perspective."""
    return np.sign(mtm) * np.maximum(np.abs(mtm) - threshold, 0.0)


def _transfer_boundary(mta: float) -> float:
    """Accept numerical ties. The tolerance stays below a cent even at the USD limit."""
    return mta - min(mta / 2, max(0.0005, float(16 * np.spacing(float(mta)))))


def initial_vm(value: float, csa: CSA) -> float:
    """The first transfer is assumed settled on the valuation date."""
    if not csa.margined:
        return 0.0
    due = max(abs(value) - csa.threshold, 0.0)
    return float(np.copysign(due, value)) if due >= _transfer_boundary(csa.mta) else 0.0


def margin_balances(marks: Array, discounts: Array, csa: CSA) -> Array:
    """Balances in time-zero units. MTA tests changes to accrued VM, not gross MTM."""
    required = target(marks, csa.threshold)
    if not csa.mta:
        return required * discounts
    previous = np.zeros(marks.shape[1])
    balances = np.empty_like(required)
    boundary = _transfer_boundary(csa.mta)
    for k in range(len(required)):
        transfer = required[k] - previous / discounts[k]
        previous = np.where(np.abs(transfer) >= boundary, required[k] * discounts[k], previous)
        balances[k] = previous
    return balances


def variation_margin(net: Array, discount: Array, grid: Grid, csa: CSA, end: float) -> Array:
    """Most recent settled VM plus USD money-market interest. Final release is immediate."""
    if not csa.margined:
        return np.zeros_like(net[grid.rows])
    calls = call_times(grid.evaluations, csa, end)
    rows = grid.locate(calls)
    balances = margin_balances(net[rows], discount[rows], csa)
    last = np.searchsorted(calls, grid.evaluations, side="right") - 1
    vm = balances[last] / discount[grid.rows]
    # On a settled call, cancelling the numeraire conversion can leave a
    # sub-ULP gap. Standardising that gap for wrong-way risk amplifies it.
    settled = calls[last] == grid.evaluations
    exact = target(net[grid.rows[settled]], csa.threshold)
    if csa.mta:
        previous = vm[settled]
        tol = 4 * np.spacing(np.abs(exact))
        exact = np.where(np.abs(previous - exact) <= tol, exact, previous)
    vm[settled] = exact
    vm[grid.evaluations >= end - 1e-10] = 0.0
    return vm


def replacement(
    net: Array, discount: Array, grid: Grid, csa: CSA, end: float, payments: dict[int, Array]
) -> Array:
    """Discount a simulated risk-free close-out and unpaid cash flows back to default.

    The conditional clean mark at default is never overwritten. Only this
    post-default loss calculation may depend on the subsequent MPOR.
    """
    if not csa.margined or not csa.mpor_days:
        return net[grid.rows]
    close = grid.locate(grid.close(csa, end))
    pv = net[close] * discount[close]
    for row, cash in payments.items():
        during_gap = (grid.rows < row) & (row <= close)
        if np.any(during_gap):
            pv[during_gap] += cash * discount[row]
    pv[grid.evaluations >= end - 1e-10] = 0.0
    return pv / discount[grid.rows]
