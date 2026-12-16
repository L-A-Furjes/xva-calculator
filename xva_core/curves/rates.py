"""Annual OIS bootstraps and log-linear discount curves in model years."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from functools import cached_property
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

Vector = NDArray[np.float64]
Nodes = tuple[float, ...]


def _grid(times: ArrayLike, quotes: ArrayLike) -> tuple[Nodes, Nodes]:
    """Normalize scalar market pillars, retaining their contractual order."""
    t, q = np.asarray(times, dtype=float), np.asarray(quotes, dtype=float)
    if t.ndim != 1 or t.shape != q.shape or not len(t):
        raise ValueError("Provide one quote per maturity in a non-empty vector.")
    if not (np.isfinite(t).all() and np.isfinite(q).all()):
        raise ValueError("Market maturities and quotes must be finite.")
    if t[0] <= 0 or t[-1] > 100 or np.any(np.diff(t) < 1e-8):
        raise ValueError("Maturities must be positive, distinct, increasing and at most 100 years.")
    return tuple(map(float, t)), tuple(map(float, q))


def _shift(quotes: Nodes, shift: ArrayLike) -> Nodes:
    bump = np.asarray(shift, dtype=float)
    if bump.ndim and bump.shape != (len(quotes),):
        raise ValueError("Supply a scalar or exactly one decimal shift per pillar.")
    return tuple(map(float, np.asarray(quotes) + bump))


def _years(t: ArrayLike) -> Vector:
    x = np.asarray(t, dtype=float)
    if np.any(x < 0) or not np.isfinite(x).all():
        raise ValueError("Time must be finite and non-negative.")
    return x


def schedule(end: float, period: float = 1.0) -> tuple[Vector, Vector]:
    """Payments in arrears from zero, with the last accrual shortened for stubs."""
    dates = np.append(np.arange(period, end - 1e-10, period), end)
    return dates, np.diff(dates, prepend=0.0)


@dataclass(frozen=True)
class OISCurve:
    """Discount curve with constant instantaneous forwards between consecutive nodes.

    The constructor below stores par quotes and their fitted discount factors.
    Use :func:`bootstrap_ois` when constructing a curve from market inputs.
    """

    times: Nodes
    rates: Nodes
    dfs: Nodes

    def __post_init__(self) -> None:
        _grid(self.times, self.rates)
        _, dfs = _grid(self.times, self.dfs)
        if min(dfs) <= 0:
            raise ValueError("All OIS discount factors must be positive.")

    @cached_property
    def _knots(self) -> tuple[Nodes, Nodes]:
        return (0.0, *self.times), (0.0, *map(math.log, self.dfs))

    @cached_property
    def _slopes(self) -> Nodes:
        times, logs = self._knots
        return tuple(map(float, np.diff(logs) / np.diff(times)))

    @overload
    def df(self, t: float) -> float: ...

    @overload
    def df(self, t: Vector) -> Vector: ...

    def df(self, t: ArrayLike) -> float | Vector:
        """Return P(0,t), extrapolating the last instantaneous forward."""
        times, logs = self._knots
        if isinstance(t, (float, int, np.floating, np.integer)):
            if t < 0 or not math.isfinite(t):
                raise ValueError("Time must be finite and non-negative.")
            i = min(bisect_right(times, t) - 1, len(times) - 2)
            return math.exp(logs[i] + self._slopes[i] * (t - times[i]))
        t_arr = _years(t)
        log_df = np.interp(t_arr, times, logs)
        return np.exp(log_df + self._slopes[-1] * np.maximum(t_arr - times[-1], 0))

    @overload
    def zero(self, t: float) -> float: ...

    @overload
    def zero(self, t: Vector) -> Vector: ...

    def zero(self, t: ArrayLike) -> float | Vector:
        """Continuously compounded zero rate. At zero, use the initial forward."""
        t_arr = _years(t)
        out = np.full(t_arr.shape, -self._slopes[0])
        np.divide(-np.log(self.df(t_arr)), t_arr, where=t_arr > 0, out=out)
        return float(out) if not out.ndim else out

    @overload
    def forward(self, t1: float, t2: float) -> float: ...

    @overload
    def forward(self, t1: Vector, t2: Vector) -> Vector: ...

    def forward(self, t1: ArrayLike, t2: ArrayLike) -> float | Vector:
        """Continuously compounded interval forward rate between two dates."""
        left, right = _years(t1), _years(t2)
        if np.any(right <= left):
            raise ValueError("A forward rate requires increasing times.")
        result = np.log(self.df(left) / self.df(right)) / (right - left)
        return float(result) if not np.ndim(result) else result

    @cached_property
    def fitted(self) -> Nodes:
        """Reprice each quoted swap from the final curve, in decimal rates."""
        return tuple(self.par(t) for t in self.times)

    def par(self, maturity: float) -> float:
        if not (0 < maturity <= 100):
            raise ValueError("OIS maturity must be positive and at most 100 years.")
        dates, accrual = schedule(maturity)
        annuity = float(accrual @ self.df(dates))
        return (1.0 - self.df(maturity)) / annuity

    def bumped(self, shift: ArrayLike) -> OISCurve:
        """Rebootstrap after an absolute parallel or vector bump of par quotes."""
        return bootstrap_ois(self.times, _shift(self.rates, shift))


def bootstrap_ois(times: ArrayLike, rates: ArrayLike) -> OISCurve:
    """Solve par OIS equations sequentially, allowing gaps in annual pillars.

    Each new instrument depends only on already calibrated nodes and the next
    log-discount slope. A rate is a decimal par coupon, never a zero rate.
    """
    t, q = _grid(times, rates)
    knots, logs = [0.0], [0.0]
    for maturity, coupon in zip(t, q, strict=True):
        dates, accrual = schedule(maturity)
        previous = knots[-1]
        earlier = dates <= previous
        known = float(accrual[earlier] @ np.exp(np.interp(dates[earlier], knots, logs)))
        gaps = dates[~earlier] - previous
        weights = coupon * accrual[~earlier]
        weights[-1] += 1.0
        target = (1.0 - coupon * known) / math.exp(logs[-1])

        # Annualized forward rates beyond this deliberately broad bound suggest
        # incompatible pillars or a percent vs decimal unit error.
        def residual(f: float, g: Vector = gaps, w: Vector = weights, y: float = target) -> float:
            return float(w @ np.exp(-f * g)) - y

        if target <= 0 or residual(-1.0) < 0 or residual(1.0) > 0:
            raise ValueError(f"OIS quotes imply an invalid discount segment at {maturity:g}Y.")
        forward = brentq(residual, -1.0, 1.0, xtol=2e-14)
        logs.append(logs[-1] - forward * (maturity - previous))
        knots.append(maturity)

    curve = OISCurve(t, q, tuple(map(math.exp, logs[1:])))
    if not np.allclose(q, curve.fitted, atol=1e-10, rtol=0):
        raise ValueError("The OIS curve failed its repricing tolerance.")
    return curve
