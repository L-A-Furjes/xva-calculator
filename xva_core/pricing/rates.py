"""Hull–White term structures and USD-measure simulation states."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from xva_core.domain import EVENT_DECIMALS, number

Array = NDArray[np.float64]
Indices = NDArray[np.intp]

# Resolve round-off at a contractual event, e.g. 3 * (1/12) versus a grid point.
TIME_TOL = 1e-10


class Curve(Protocol):
    """Discount factor for one unit of the curve's currency at time t."""

    def df(self, t: float | Array) -> float | Array: ...


def discount_factors(curve: Curve, t: float | Array) -> Array:
    """Check all requested maturities, including extrapolated cash-flow dates."""
    df = np.asarray(curve.df(t), dtype=float)
    if df.shape != np.shape(t) or not np.all(np.isfinite(df) & (df > 0)):
        raise ValueError("The initial curve must supply one positive finite DF per date.")
    return df


def loading(a: float, tau: Array) -> Array:
    """Bond duration B(t,T) for tau = T - t, with the Ho–Lee limit at a = 0."""
    return tau if a == 0 else -np.expm1(-a * tau) / a


@dataclass(frozen=True)
class SpotVol:
    """Piecewise-constant EUR/USD spot volatility.

    Each level applies up to its own date. The last one extends without end, so
    a single pair describes a flat volatility.
    """

    times: tuple[float, ...]
    levels: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.times or len(self.times) != len(self.levels):
            raise ValueError("Give one spot volatility per date.")
        for t, level in zip(self.times, self.levels, strict=True):
            number("Volatility date", t, np.finfo(float).eps, np.inf)
            number("fx_vol", level, 0.0, np.inf)
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("Volatility dates must increase.")

    def at(self, t: float | Array) -> Array:
        """Level that applies just after each date."""
        rows = np.searchsorted(self.times, t, side="right")
        return np.asarray(self.levels)[np.minimum(rows, len(self.levels) - 1)]

    def steps(self, end: float) -> Iterator[tuple[float, float, float]]:
        """Split [0, end] into (start, stop, level) intervals."""
        start = 0.0
        for stop, level in zip((*self.times[:-1], np.inf), self.levels, strict=True):
            if start >= end:
                return
            yield start, min(stop, end), level
            start = stop


@dataclass(frozen=True)
class Model:
    """One fitted short-rate curve per currency, with USD per EUR spot.

    Volatilities are annualised. Rate inputs are decimals. The default dynamics
    are illustrative model assumptions, independent of the two supplied curves.
    """

    usd: Curve
    eur: Curve
    spot: float
    a_usd: float = 0.10
    sigma_usd: float = 0.010
    a_eur: float = 0.08
    sigma_eur: float = 0.008
    fx_vol: float | SpotVol = 0.10
    rho_de: float = 0.45
    rho_dx: float = -0.18
    rho_ex: float = 0.12

    def __post_init__(self) -> None:
        number("EUR/USD spot", self.spot, np.finfo(float).tiny, np.inf)
        for key in ("a_usd", "a_eur", "sigma_usd", "sigma_eur"):
            number(key, getattr(self, key), 0.0, np.inf)
        if not isinstance(self.fx_vol, SpotVol):
            number("fx_vol", self.fx_vol, 0.0, np.inf)
        for key in ("rho_de", "rho_dx", "rho_ex"):
            number(key, getattr(self, key), -1.0, 1.0)
        # Schur complement of the USD driver. At |rho_de| = 1 the EUR
        # driver is fixed, so its FX correlation is no longer a free input.
        bound = np.sqrt((1 - self.rho_de**2) * (1 - self.rho_dx**2))
        if abs(self.rho_ex - self.rho_de * self.rho_dx) > bound + 1e-13:
            raise ValueError(
                "The USD, EUR and FX correlation matrix must be positive semidefinite."
            )
        for curve in (self.usd, self.eur):
            if abs(float(discount_factors(curve, 0.0)) - 1.0) > 1e-12:
                raise ValueError("Both initial discount curves must start at one.")

    @property
    def spot_vol(self) -> SpotVol:
        """The spot volatility by date, including when it is one flat number."""
        if isinstance(self.fx_vol, SpotVol):
            return self.fx_vol
        return SpotVol((1.0,), (self.fx_vol,))

    @property
    def correlation(self) -> Array:
        """Instantaneous Brownian correlation in USD rate, EUR rate, FX order."""
        return np.array(
            [
                [1.0, self.rho_de, self.rho_dx],
                [self.rho_de, 1.0, self.rho_ex],
                [self.rho_dx, self.rho_ex, 1.0],
            ]
        )

    def rates(self, currency: str) -> tuple[Curve, float, float]:
        """Get the discount curve, mean reversion and rate volatility."""
        if currency == "USD":
            return self.usd, self.a_usd, self.sigma_usd
        if currency == "EUR":
            return self.eur, self.a_eur, self.sigma_eur
        raise ValueError("Only USD and EUR rates are modelled.")


@dataclass(frozen=True, eq=False)
class States:
    """Time-by-path arrays. The second half of each row is antithetic.

    The short rate is the initial instantaneous forward plus the deterministic
    convexity shift and x. The EUR factor includes its USD-measure drift.
    Both discount arrays invert a realised money-market account in local units.
    USD discounting brings values back to today. Each account also compounds
    its own overnight rate over a floating coupon period.
    """

    model: Model
    times: Array
    x_usd: Array
    x_eur: Array
    spot: Array
    discount: Array
    discount_eur: Array

    @cached_property
    def event_times(self) -> Array:
        """Canonical event identities used for accrual and payment decisions."""
        return np.round(self.times, EVENT_DECIMALS)

    def factor(self, currency: str) -> Array:
        """Short-rate factor of one currency, by date and path."""
        return self.x_usd if currency == "USD" else self.x_eur

    def compounded(self, currency: str, start: int, rows: Indices) -> Array:
        """Growth of one currency unit rolled overnight from row start to each later row."""
        account = self.discount if currency == "USD" else self.discount_eur
        growth: Array = account[start] / account[rows]
        return growth

    def bond(self, currency: str, t_index: int, maturity: float) -> Array:
        """Conditional local-currency price P(t,T) across paths, even for off-grid T."""
        if (
            isinstance(t_index, bool)
            or not isinstance(t_index, (int, np.integer))
            or not 0 <= t_index < len(self.times)
        ):
            raise ValueError("The observation time must be on the simulation grid.")
        number("Bond maturity", maturity, 0.0, np.inf)
        if maturity < self.times[t_index] - TIME_TOL:
            raise ValueError("The bond maturity must be at or after the observation time.")
        row: Array = Bonds(self, currency, np.array([t_index])).at(maturity)[0]
        return row


class Bonds:
    """Reuse the initial curve and affine coefficients across payment dates.

    Rows must be ordered in time. Callers request the live prefix for each bond.
    No realised discount factor enters a conditional bond price.
    """

    def __init__(self, states: States, currency: str, rows: Indices):
        self.curve, self.a, sigma = states.model.rates(currency)
        self.times = states.times[rows]
        self.factors = states.factor(currency)
        self.rows = rows
        self.log_df = np.log(discount_factors(self.curve, self.times))
        self.shift = 0.5 * (sigma * loading(self.a, self.times)) ** 2
        self.half_var = 0.5 * sigma**2 * loading(2 * self.a, self.times)

    def at(self, maturity: float | Array, stop: int | None = None) -> Array:
        """Price to a common T or to one T per row up to, but excluding, stop."""
        tau = maturity - self.times[:stop]
        b = loading(self.a, tau)
        convexity = -b * (self.shift[:stop] + b * self.half_var[:stop])
        log_scale = convexity + np.log(discount_factors(self.curve, maturity)) - self.log_df[:stop]
        result = self.factors[self.rows[:stop]]
        result *= -b[:, None]
        result += log_scale[:, None]
        try:
            with np.errstate(over="raise", under="raise", invalid="raise"):
                np.exp(result, out=result)
        except FloatingPointError as exc:
            raise ValueError("A conditional bond price exceeds the numeric range.") from exc
        result[np.abs(tau) <= TIME_TOL] = 1.0
        return result
