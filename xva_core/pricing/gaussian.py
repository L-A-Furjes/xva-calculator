"""Exact Gaussian transitions under the USD money-market measure."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import expm

from xva_core.domain import number

from .rates import Array, Model, States, discount_factors, loading


def _factor(cov: Array, h: float, a_d: float, a_e: float, de: float, dx: float, ex: float) -> Array:
    """Couple the three Brownian increments, then the two independent-of-endpoint bridges.

    This ordering leaves USD paths unchanged when a correlation moves. FX-only
    correlations cannot change either currency's centred rate drivers. Perfect
    correlations are valid. Only floating-point noise can violate a bound here
    because Model has already validated the full Brownian correlation matrix.
    """
    brownian = np.zeros((3, 5))
    brownian[0, 0] = 1.0
    brownian[1, :2] = de, math.sqrt(1 - de**2)
    free = math.sqrt(1 - dx**2)
    projection = (ex - de * dx) / brownian[1, 1] if brownian[1, 1] else 0.0
    projection = min(free, max(-free, projection))
    brownian[2, :3] = dx, projection, math.sqrt(max(0.0, free**2 - projection**2))
    wd, we, wx = brownian * math.sqrt(h)

    # For each unit OU, X + a J = W, where J is its time integral over h.
    # Regress J on W. The two residuals are jointly independent of all three
    # Brownian endpoints, but they retain their own cross-currency covariance.
    bd = (cov[0, 1] + a_d * cov[1, 1]) / h
    be = (cov[2, 3] + a_e * cov[3, 3]) / h
    sd = math.sqrt(cov[1, 1] - h * bd**2)
    se = math.sqrt(cov[3, 3] - h * be**2)
    rho = de if a_d == a_e else (cov[1, 3] - h * de * bd * be) / (sd * se)
    rho = min(1.0, max(-1.0, rho))
    jd, je = bd * wd, be * we
    jd[3] = sd
    je[3:] = se * rho, se * math.sqrt(1 - rho**2)
    return np.stack((wd - a_d * jd, jd, we - a_e * je, je, wx))


@lru_cache(maxsize=512)
def _transition(
    dt: float, a_d: float, a_e: float, de: float, dx: float, ex: float
) -> tuple[Array, Array, Array]:
    """Transition, covariance and covariance root for unit-volatility states.

    The five coordinates are the USD OU factor and its integral, the EUR
    counterparts, then FX Brownian motion. Van Loan's block exponential gives
    both exp(A h) and the covariance integral for a linear Gaussian system.
    """
    drift = np.zeros((5, 5))
    drift[0, 0], drift[2, 2] = -a_d, -a_e
    drift[1, 0] = drift[3, 2] = 1
    noise = np.zeros_like(drift)
    noise[::2, ::2] = [[1, de, dx], [de, 1, ex], [dx, ex, 1]]
    block = np.block([[drift, noise], [np.zeros_like(drift), -drift.T]])
    # Prevent exp(+a h) in the auxiliary block from swamping long transitions.
    splits = max(0, math.ceil(math.log2(max(1.0, dt * max(a_d, a_e)))))
    joint = expm(block * (dt / 2**splits))
    transition = joint[:5, :5]
    cov = joint[:5, 5:] @ transition.T
    for _ in range(splits):
        cov = cov + transition @ cov @ transition.T
        transition = transition @ transition
    cov = (cov + cov.T) * 0.5
    return transition, cov, _factor(cov, dt, a_d, a_e, de, dx, ex)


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
            model.fx_vol,
        ]
    )
    return float(np.linalg.norm(weights @ root) / math.sqrt(expiry))


def simulate(model: Model, times: ArrayLike, paths: int, seed: int) -> States:
    """Sample exact joint states on an arbitrary increasing year-fraction grid.

    The RNG belongs to this call. Reuse its seed, grid and path count for paired
    scenarios. Column j is paired with j + paths / 2. Memory for random draws
    is bounded by the current step, independent of the length of the grid.
    """
    grid = np.array(times, dtype=float, copy=True)
    if (
        grid.ndim != 1
        or grid.size == 0
        or grid[0] != 0
        or not np.isfinite(grid).all()
        or np.any(np.diff(grid) <= 0)
    ):
        raise ValueError("Use finite, strictly increasing times starting at zero.")
    if not isinstance(paths, (int, np.integer)) or paths < 2 or paths % 2:
        raise ValueError("Antithetic simulation requires a positive even path count.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Set a non-negative integer random seed.")

    rng = np.random.default_rng(seed)
    n = paths // 2
    log_d = np.log(discount_factors(model.usd, grid))
    log_e = np.log(discount_factors(model.eur, grid))
    b_e = loading(model.a_eur, grid)
    sd, se, sx = model.sigma_usd, model.sigma_eur, model.fx_vol
    quanto = -model.rho_ex * se * sx
    xd, xe, spot, discount, discount_eur = (np.empty((len(grid), paths)) for _ in range(5))
    xd[0] = xe[0] = 0
    spot[0], discount[0], discount_eur[0] = model.spot, 1.0, 1.0

    centered = np.zeros((5, n))
    variance = np.zeros((5, 5))
    for k, dt in enumerate(np.diff(grid), start=1):
        a, q, root = _transition(
            float(dt),
            model.a_usd,
            model.a_eur,
            model.rho_de,
            model.rho_dx,
            model.rho_ex,
        )
        centered = a @ centered + root @ rng.standard_normal((5, n))
        variance = a @ variance @ a.T + q
        # The variance of each integrated OU is the convexity correction for
        # exact curve fit. Integral B(u) du = B(t)^2 / 2 + a * integral B(u)^2 du.
        var_d, var_e = variance[1, 1], variance[3, 3]
        mean_d = -log_d[k] + 0.5 * sd**2 * var_d
        mean_e = (
            -log_e[k] + 0.5 * se**2 * var_e + quanto * (0.5 * b_e[k] ** 2 + model.a_eur * var_e)
        )
        mean_log_fx = mean_d - mean_e - 0.5 * sx**2 * grid[k]
        int_d, int_e = sd * centered[1], se * centered[3]
        fx_shock = int_d - int_e + sx * centered[4]

        xd[k, :n] = sd * centered[0]
        xd[k, n:] = -xd[k, :n]
        xe[k, :n] = quanto * b_e[k] + se * centered[2]
        xe[k, n:] = quanto * b_e[k] - se * centered[2]
        # Store logs first and exponentiate all rows in place at the end.
        discount[k, :n], discount[k, n:] = -mean_d - int_d, -mean_d + int_d
        discount_eur[k, :n], discount_eur[k, n:] = -mean_e - int_e, -mean_e + int_e
        spot[k, :n], spot[k, n:] = mean_log_fx + fx_shock, mean_log_fx - fx_shock

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for values in (discount, discount_eur, spot):
            np.exp(values[1:], out=values[1:])
        spot[1:] *= model.spot
    if not all(v.min() > 0 and np.isfinite(v.max()) for v in (discount, discount_eur, spot)):
        raise ValueError("Rate or FX paths exceeded the numeric range. Check units and horizon.")
    return States(model, grid, xd, xe, spot, discount, discount_eur)
