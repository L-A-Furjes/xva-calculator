"""Bootstrap the EUR/USD spot volatility to an ATM strip under stochastic rates."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from xva_core.domain import number

from .gaussian import _transition
from .rates import Model, SpotVol, loading


def _loading_integral(a: float, tau: float) -> float:
    """Integral of the bond loading B over [0, tau], stable as a vanishes."""
    x = a * tau
    if x < 1e-4:
        return tau**2 * (0.5 - x / 6 + x**2 / 24)
    return (tau - float(loading(a, np.asarray(tau)))) / a


def _rate_variance(model: Model, expiry: float, maturity: float) -> float:
    """Variance of the log forward from the two rate factors alone."""
    _, _, root = _transition(
        expiry, model.a_usd, model.a_eur, model.rho_de, model.rho_dx, model.rho_ex
    )
    remaining = np.asarray(maturity - expiry)
    # log F(t,T) = log S(t) + log P_EUR(t,T) - log P_USD(t,T).
    weights = np.array(
        [
            model.sigma_usd * loading(model.a_usd, remaining),
            model.sigma_usd,
            -model.sigma_eur * loading(model.a_eur, remaining),
            -model.sigma_eur,
            0.0,
        ]
    )
    shock = weights @ root
    return float(shock @ shock)


def _cross(model: Model, start: float, stop: float, maturity: float) -> float:
    """Covariance of the forward's rate shocks with a unit spot shock over [start, stop]."""

    def area(a: float) -> float:
        return _loading_integral(a, maturity - start) - _loading_integral(a, maturity - stop)

    usd = model.rho_dx * model.sigma_usd * area(model.a_usd)
    return usd - model.rho_ex * model.sigma_eur * area(model.a_eur)


def fx_forward_vol(model: Model, expiry: float, maturity: float | None = None) -> float:
    """Annualised Black volatility of a EUR/USD option, in decimal units.

    The option exercises at expiry on a forward delivered at maturity, which
    defaults to expiry. A Gaussian change to the delivery-forward measure
    shifts the log-forward mean and preserves its variance.
    """
    number("Option expiry", expiry, np.finfo(float).eps, np.inf)
    if maturity is None:
        maturity = expiry
    number("FX delivery", maturity, expiry, np.inf)
    variance = _rate_variance(model, expiry, maturity)
    for start, stop, level in model.spot_vol.steps(expiry):
        variance += 2 * level * _cross(model, start, stop, maturity) + level**2 * (stop - start)
    return math.sqrt(max(variance, 0.0) / expiry)


def bootstrap_fx_vol(model: Model, quotes: Iterable[tuple[float, float]]) -> SpotVol:
    """Solve one spot volatility per ATM expiry, shortest first.

    Quotes are (expiry, Black vol) with delivery at expiry. Rate dynamics and
    correlations stay fixed, so each new level is the root of a quadratic. If a
    quoted variance is too low to reach, keep the smallest attainable one. The
    gap then shows up when fx_forward_vol is compared with the quote.
    """
    strip = sorted(quotes)
    levels: list[float] = []
    times: list[float] = []
    for expiry, vol in strip:
        number("FX expiry", expiry, 1 / 366, 50)
        number("Black volatility", vol, np.finfo(float).tiny, 4)
        known = _rate_variance(model, expiry, expiry)
        start = 0.0
        for stop, level in zip(times, levels, strict=True):
            known += 2 * level * _cross(model, start, stop, expiry) + level**2 * (stop - start)
            start = stop
        dt = expiry - start
        if dt <= 0:
            raise ValueError("Provide one ATM volatility per FX expiry.")
        # level² dt + 2 c level = gap. Choose the form that avoids a subtraction.
        c, gap = _cross(model, start, expiry, expiry), vol**2 * expiry - known
        root = math.sqrt(max(c**2 + dt * gap, 0.0))
        level = gap / (root + c) if c > 0 else (root - c) / dt
        times.append(expiry)
        levels.append(max(level, 0.0))
    return SpotVol(tuple(times), tuple(levels))
