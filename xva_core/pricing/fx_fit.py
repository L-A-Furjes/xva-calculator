"""One constant EUR/USD diffusion fitted to an ATM Black volatility strip."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from xva_core.domain import number

from .gaussian import _transition, fx_forward_vol
from .rates import Model


@dataclass(frozen=True)
class FXFit:
    """Residuals are model minus observed volatility, in basis points of volatility."""

    sigma: float
    rmse_bp: float
    residuals_bp: tuple[float, ...]


def fit_fx_vol(model: Model, quotes: Sequence[tuple[float, float]]) -> FXFit:
    """Minimise squared errors in annualised implied variances over all expiries.

    The quotes are (expiry, Black vol) with delivery at expiry. Holding rate
    dynamics and correlations fixed makes each variance quadratic in the FX
    diffusion. Test all stationary points and both ends of the allowed range.
    """
    if len({t for t, _ in quotes}) != len(quotes) or len(quotes) < 2:
        raise ValueError("Provide at least two distinct FX expiries with no duplicates.")

    coeffs = []
    for t, vol in quotes:
        number("FX expiry", t, 1 / 365, 50)
        number("Black volatility", vol, np.finfo(float).tiny, 1)
        _, _, root = _transition(
            t, model.a_usd, model.a_eur, model.rho_de, model.rho_dx, model.rho_ex
        )
        # Forward at option expiry. EUR and USD rate integrals enter with opposite signs.
        rates = model.sigma_usd * root[1] - model.sigma_eur * root[3]
        b = rates @ root[4] / t
        c = rates @ rates / t - vol**2
        coeffs.append((b, c))
    bvec, cvec = np.asarray(coeffs).T
    # r_i(x) = x² + 2 b_i x + c_i. Solve sum_i r_i(x)(x+b_i) = 0.
    stationary = np.roots([1, 3 * bvec.mean(), (2 * bvec**2 + cvec).mean(), (bvec * cvec).mean()])
    candidates = [0.0, 1.0]
    candidates += [float(x.real) for x in stationary if abs(x.imag) <= 1e-10 and 0 < x.real < 1]

    def error(x: float) -> float:
        residuals = x**2 + 2 * bvec * x + cvec
        return float(residuals @ residuals)

    sigma = min(candidates, key=error)
    if not 0 < sigma < 1 - 64 * np.finfo(float).eps:
        raise ValueError(
            "The FX variance fit reaches its 0–100% boundary. Review the model inputs."
        )

    def is_tied(other: float) -> bool:
        if np.isclose(other, sigma, rtol=1e-7, atol=0):
            return False
        # The loss has units of volatility to the fourth power. A fixed
        # absolute tolerance would equate tiny positive volatilities with zero.
        size = max(other, sigma)
        terms = size**2 + 2 * np.abs(bvec) * size + np.abs(cvec)
        noise = (64 * np.finfo(float).eps) ** 2 * float(terms @ terms)
        return bool(np.isclose(error(other), error(sigma), rtol=1e-10, atol=noise))

    if any(is_tied(other) for other in candidates):
        raise ValueError("The FX strip does not identify a unique diffusion. Review the inputs.")
    calibrated = replace(model, fx_vol=sigma)
    residuals = tuple((fx_forward_vol(calibrated, t) - vol) * 1e4 for t, vol in quotes)
    return FXFit(sigma, float(np.sqrt(np.mean(np.square(residuals)))), residuals)
