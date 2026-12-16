"""Reduced-form credit calibration with continuous protection and accrual on default."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import overload

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq
from scipy.special import exprel

from .rates import Nodes, OISCurve, Vector, _grid, _shift, _years, schedule


@dataclass(frozen=True)
class CreditQuotes:
    """Running par CDS spreads in decimal units."""

    times: Nodes
    spreads: Nodes

    def __post_init__(self) -> None:
        _grid(self.times, self.spreads)
        if min(self.spreads) < 0:
            raise ValueError("Negative CDS par spreads cannot imply non-negative hazards.")

    def bumped(self, shift: ArrayLike) -> CreditQuotes:
        """Shift the input spreads. Refit hazards before computing sensitivities."""
        return CreditQuotes(self.times, _shift(self.spreads, shift))


@dataclass(frozen=True)
class CreditCurve(CreditQuotes):
    """Piecewise-constant hazard curve with the last segment extended flat."""

    recovery: float
    hazards: Nodes
    fitted: Nodes

    def __post_init__(self) -> None:
        super().__post_init__()
        _grid(self.times, self.hazards)
        _grid(self.times, self.fitted)
        if min(self.hazards) < 0 or not 0 <= self.recovery <= 1:
            raise ValueError("Invalid hazard or recovery.")

    @cached_property
    def _knots(self) -> tuple[Vector, Vector]:
        t = np.array((0.0, *self.times))
        integral = np.append(0.0, np.cumsum(np.diff(t) * self.hazards))
        return t, integral

    @overload
    def survival(self, t: float) -> float: ...

    @overload
    def survival(self, t: Vector) -> Vector: ...

    def survival(self, t: ArrayLike) -> float | Vector:
        """Unconditional probability of no default by time t."""
        years = _years(t)
        x, y = self._knots
        cumulative = np.interp(years, x, y)
        tail = self.hazards[-1] * np.maximum(years - x[-1], 0.0)
        out = np.exp(-cumulative - tail)
        return float(out) if not years.ndim else out


def _first_moment(z: Vector) -> Vector:
    """Return integral of u exp(-zu) on [0,1] without loss of precision near zero."""
    small = np.abs(z) < 1e-3
    result = np.empty_like(z)
    x = z[small]
    result[small] = 0.5 - x / 3 + x**2 / 8 - x**3 / 30 + x**4 / 144
    x = z[~small]
    result[~small] = (-np.expm1(-x) - x * np.exp(-x)) / x**2
    return result


class _CDS:
    """Precompute the joint integration grid for a single quarterly CDS."""

    def __init__(self, end: float, nodes: Nodes, discount: OISCurve) -> None:
        payments, accrual = schedule(end, 0.25)
        grid = np.unique((0.0, *payments, *nodes, *discount.times))
        grid = grid[grid <= end]
        dfs = discount.df(grid)
        self.dt = np.diff(grid)
        self.log_ratio = -np.diff(np.log(dfs))
        self.start_df = dfs[:-1]
        self.hazard_index = np.searchsorted(nodes, grid[1:])
        self.coupons = np.searchsorted(grid, payments) - 1
        self.discounted_accrual = accrual * dfs[1:][self.coupons]
        prior = np.searchsorted(payments, grid[:-1], side="right")
        self.elapsed = grid[:-1] - np.append(0, payments)[prior]

    def spread(self, hazards: Vector, lgd: float) -> float:
        """Par spread for unit notional and immediate payment at default.

        Split at every premium, discount and hazard knot. On each interval the
        risky discount factor decays exponentially. Its zeroth and first moments
        give the exact protection and accrued-premium contributions.
        """
        dh = hazards[self.hazard_index] * self.dt
        survival = np.exp(-np.cumsum(dh))
        z = self.log_ratio + dh
        scale = np.append(1.0, survival[:-1]) * self.start_df * dh
        protection = scale * exprel(-z)
        accrued = self.elapsed @ protection + (scale * self.dt) @ _first_moment(z)
        scheduled = self.discounted_accrual @ survival[self.coupons]
        return float(lgd * protection.sum() / (scheduled + accrued))


def bootstrap_cds(
    times: ArrayLike, spreads: ArrayLike, recovery: float, discount: OISCurve
) -> CreditCurve:
    """Bootstrap non-negative hazards from running spreads with zero upfront.

    Premium dates start a quarter after valuation. The final coupon can be
    short. A positive spread with 100% recovery is inconsistent with this model.
    """
    t, s = _grid(times, spreads)
    if min(s) < 0:
        raise ValueError("CDS par spreads must be non-negative.")
    if not 0 <= recovery <= 1 or (recovery == 1 and max(s) > 0):
        raise ValueError("Recovery must be in [0,1] and below 100% for positive CDS spreads.")

    contracts = [_CDS(end, t, discount) for end in t]
    hazards = np.zeros(len(t))
    lgd = 1.0 - recovery
    for i, (contract, target) in enumerate(zip(contracts, s, strict=True)):

        def residual(h: float, idx: int = i, cds: _CDS = contract, quote: float = target) -> float:
            hazards[idx] = h
            return cds.spread(hazards, lgd) - quote

        lower = residual(0.0)
        if abs(lower) < 5e-14:
            continue
        if lower > 0 or residual(100.0) < 0:
            raise ValueError(
                f"No feasible non-negative CDS hazard at {t[i]:g}Y. Check the spread curve."
            )
        hazards[i] = brentq(residual, 0.0, 100.0, xtol=2e-14)

    fitted = tuple(c.spread(hazards, lgd) for c in contracts)
    if not np.allclose(fitted, s, atol=1e-10, rtol=0.0):
        raise ValueError("The credit curve failed its repricing tolerance.")
    return CreditCurve(t, s, recovery, tuple(map(float, hazards)), fitted)
