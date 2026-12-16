"""Exact Gaussian transitions under the USD money-market measure."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import expm

from .rates import TIME_TOL, Array, Model, States, discount_factors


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


def simulate(model: Model, times: ArrayLike, paths: int, seed: int) -> States:
    """Sample exact joint states on an arbitrary increasing year-fraction grid.

    The RNG belongs to this call. Reuse its seed, grid and path count for paired
    scenarios. Column j is paired with j + paths / 2. Memory for random draws
    is bounded by the current step, independent of the length of the grid.
    A change of spot volatility between two requested times gets its own step.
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
    sd, se = model.sigma_usd, model.sigma_eur
    vol = model.spot_vol
    knots = [t for t in vol.times[:-1] if t < grid[-1] and np.abs(grid - t).min() > TIME_TOL]
    clock = np.sort(np.append(grid, knots))
    levels = vol.at((clock[1:] + clock[:-1]) / 2)
    xd, xe, spot, discount, discount_eur = (np.empty((len(grid), paths)) for _ in range(5))
    xd[0] = xe[0] = 0
    spot[0], discount[0], discount_eur[0] = model.spot, 1.0, 1.0

    centered = np.zeros((5, n))
    variance = np.zeros((5, 5))
    fx_shock = np.zeros(n)
    quanto = quanto_area = half_variance = 0.0
    k = 0
    for t, dt, sx in zip(clock[1:], np.diff(clock), levels, strict=True):
        a, q, root = _transition(
            float(dt),
            model.a_usd,
            model.a_eur,
            model.rho_de,
            model.rho_dx,
            model.rho_ex,
        )
        shock = root @ rng.standard_normal((5, n))
        centered = a @ centered + shock
        variance = a @ variance @ a.T + q
        fx_shock += sx * shock[4]
        half_variance += 0.5 * sx**2 * dt
        # Mean of the EUR factor under the USD measure, then of its time integral.
        # Integral B(u) du = B(t)^2 / 2 + a * integral B(u)^2 du over one step.
        b, pull = a[3, 2], -model.rho_ex * se * sx
        quanto_area += quanto * b + pull * (0.5 * b**2 + model.a_eur * q[3, 3])
        quanto = a[2, 2] * quanto + pull * b
        if t != grid[k + 1]:
            continue
        k += 1
        # The variance of each integrated OU is the convexity correction for
        # an exact fit to the initial curve.
        mean_d = -log_d[k] + 0.5 * sd**2 * variance[1, 1]
        mean_e = -log_e[k] + 0.5 * se**2 * variance[3, 3] + quanto_area
        mean_log_fx = mean_d - mean_e - half_variance
        int_d, int_e = sd * centered[1], se * centered[3]
        log_fx = int_d - int_e + fx_shock

        xd[k, :n] = sd * centered[0]
        xd[k, n:] = -xd[k, :n]
        xe[k, :n] = quanto + se * centered[2]
        xe[k, n:] = quanto - se * centered[2]
        # Store logs first and exponentiate all rows in place at the end.
        discount[k, :n], discount[k, n:] = -mean_d - int_d, -mean_d + int_d
        discount_eur[k, :n], discount_eur[k, n:] = -mean_e - int_e, -mean_e + int_e
        spot[k, :n], spot[k, n:] = mean_log_fx + log_fx, mean_log_fx - log_fx

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for values in (discount, discount_eur, spot):
            np.exp(values[1:], out=values[1:])
        spot[1:] *= model.spot
    if not all(v.min() > 0 and np.isfinite(v.max()) for v in (discount, discount_eur, spot)):
        raise ValueError("Rate or FX paths exceeded the numeric range. Check units and horizon.")
    return States(model, grid, xd, xe, spot, discount, discount_eur)
