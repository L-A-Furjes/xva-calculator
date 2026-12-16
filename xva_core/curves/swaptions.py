"""Hull–White calibration to compatible, physically settled ATM normal swaptions."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import logsumexp, ndtr

from .rates import OISCurve, Vector, schedule


@dataclass(frozen=True)
class FitPoint:
    """Expiry and underlying tenor in years, normal vols in rate units per √year."""

    expiry: float
    tenor: float
    observed: float | None
    fitted: float | None = None

    @property
    def residual_bp(self) -> float | None:
        if self.fitted is None or self.observed is None:
            return None
        return (self.fitted - self.observed) * 1e4


@dataclass(frozen=True)
class HWFit:
    """One-factor parameters and quote-level evidence for their origin."""

    a: float
    sigma: float
    status: str
    rmse_bp: float | None
    points: tuple[FitPoint, ...]
    basis: str
    reason: str
    at_bound: bool = False

    @property
    def calibrated(self) -> bool:
        return self.rmse_bp is not None


class _Basket:
    """Precompute ATM coupons, annuities and forward bond weights for one currency."""

    def __init__(self, curve: OISCurve, points: tuple[FitPoint, ...]) -> None:
        if not points or any(not (0 < p.expiry <= 50 and 0 < p.tenor <= 50) for p in points):
            raise ValueError("Provide positive swaption expiries and tenors up to 50 years.")
        n = len(points)
        width = math.ceil(max(p.tenor for p in points))
        self.expiry = np.array([p.expiry for p in points], dtype=float)[:, None]
        self.tau = np.zeros((n, width))
        self.weight = np.zeros_like(self.tau)
        self.scale = np.zeros(n)
        for i, p in enumerate(points):
            deltas, accrual = schedule(p.tenor)
            discount = curve.df(p.expiry)
            dfs = curve.df(p.expiry + deltas)
            annuity = float(accrual @ dfs)
            par = (discount - dfs[-1]) / annuity
            coupon = par * accrual
            coupon[-1] += 1.0
            self.weight[i, : len(deltas)] = coupon * dfs / discount
            self.tau[i, : len(deltas)] = deltas
            self.scale[i] = discount * math.sqrt(2 * math.pi / p.expiry) / annuity

    def vols(self, params: Vector) -> Vector:
        """Integrate the payer payoff across the forward-measure exercise region.

        Under the expiry-forward measure each bond is its current forward times
        exp(-v Z - v²/2). The common threshold z solves the par bond equation.
        Conditional Gaussian tails then give the analytic price. At the money
        inversion of Bachelier is linear in that price.
        """
        a, sigma = params
        if sigma == 0:
            return np.zeros(len(self.scale))
        if a == 0:
            v = sigma * self.tau * np.sqrt(self.expiry)
        else:
            b = -np.expm1(-a * self.tau) / a
            v = sigma * b * np.sqrt(-np.expm1(-2 * a * self.expiry) / (2 * a))

        # expm1 uses the identity sum(weight) = 1 for an ATM coupon bond.
        # At zero coupon the last bond alone sets z = -v_last/2. This
        # starting value also avoids overshooting on long positive-rate tails.
        z = -0.5 * np.max(v, axis=1, keepdims=True)
        try:
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                for _ in range(24):
                    shift = np.expm1(-v * (z + 0.5 * v))
                    gap = (self.weight * shift).sum(axis=1, keepdims=True)
                    slope = (self.weight * v * (shift + 1)).sum(axis=1, keepdims=True)
                    if np.any(slope <= 0):
                        raise FloatingPointError("Flat coupon-bond slope.")
                    step = gap / slope
                    z += step
                    if np.max(np.abs(step)) < 1e-12:
                        break
                else:
                    raise FloatingPointError("Newton iteration did not converge.")
        except FloatingPointError:
            z = np.array([_threshold(w, row) for w, row in zip(self.weight, v, strict=True)])[
                :, None
            ]
        return self.scale * (self.weight * (ndtr(-z) - ndtr(-z - v))).sum(axis=1)


def _threshold(weights: Vector, loadings: Vector) -> float:
    """Safeguarded scalar exercise root for stressed rates and long maturities.

    Move negative coupons to the strike side. With negative par rates the
    final principal is the only positive cash flow and has the largest loading.
    The log ratio of the two positive sums therefore decreases in either case.
    """
    positive, negative = weights > 0, weights < 0
    lp = np.log(weights[positive])
    ln = np.log(-weights[negative])

    def gap(z: float) -> float:
        shift = -loadings * (z + 0.5 * loadings)
        lhs = logsumexp(lp + shift[positive])
        rhs = logsumexp(np.r_[0.0, ln + shift[negative]]) if len(ln) else 0.0
        return float(lhs - rhs)

    bound = max(1.0, float(loadings.max()))
    for _ in range(25):
        if gap(-bound) >= 0 >= gap(bound):
            return float(brentq(gap, -bound, bound, xtol=1e-13))
        bound *= 2
    raise ValueError("Cannot bracket the swaption exercise threshold.")


def hw_normal_vol(curve: OISCurve, expiry: float, tenor: float, a: float, sigma: float) -> float:
    """Exact ATM normal vol of an annual, physically settled OIS swaption."""
    if min(a, sigma) < 0 or not math.isfinite(a + sigma):
        raise ValueError("Model parameters must be finite and non-negative.")
    basket = _Basket(curve, (FitPoint(expiry, tenor, None),))
    return float(basket.vols(np.array([a, sigma]))[0])


def fit_hw(
    curve: OISCurve,
    quotes: Iterable[FitPoint],
    currency: str,
    basis: str,
    *,
    synthetic: bool = False,
) -> HWFit:
    """Fit volatility and mean reversion only to explicitly matched instruments."""
    assumptions = {"USD": (0.075, 0.0105, "SOFR"), "EUR": (0.095, 0.0085, "€STR")}
    if currency not in assumptions:
        raise ValueError("Only USD SOFR and EUR €STR are supported.")
    a, sigma, required = assumptions[currency]
    # Calibration evidence belongs to this fit alone. A prior fitted point
    # reused as input must lose its old prediction, even when the new fit fails.
    points = tuple(
        replace(p, fitted=None) for p in sorted(quotes, key=lambda x: (x.expiry, x.tenor))
    )
    if any(not (0 < p.expiry <= 50 and 0 < p.tenor <= 50) for p in points):
        raise ValueError("Swaption expiries and tenors must be positive and at most 50 years.")
    if len({(p.expiry, p.tenor) for p in points}) != len(points):
        raise ValueError("Duplicate swaption expiry and tenor.")
    available = tuple(p for p in points if p.observed is not None)
    if any(p.observed is not None and not 0 < p.observed <= 0.20 for p in available):
        raise ValueError("Normal volatilities must be positive decimals up to 0.20.")

    def assumed(reason: str) -> HWFit:
        return HWFit(a, sigma, "Model assumption", None, points, basis, reason)

    if not available:
        return assumed(f"No {currency} swaption quotes. The rate model uses assumed parameters.")
    if basis != required:
        return assumed(
            f"{basis} swaptions are display only. Calibration requires {required} projection and discounting."
        )
    if len(available) < 4 or len({round(p.expiry + p.tenor, 10) for p in available}) < 2:
        return assumed("At least four ATM quotes across distinct final maturities are required.")
    if any(p.expiry + p.tenor > curve.times[-1] + 1e-8 for p in available):
        return assumed("The OIS curve does not cover every underlying maturity.")

    basket = _Basket(curve, available)
    target = np.array([p.observed for p in available], dtype=float)

    def errors(x: Vector) -> Vector:
        return 1e4 * (basket.vols(x) - target)

    try:
        result = least_squares(
            errors,
            x0=[a, sigma],
            bounds=([0.001, 0.0001], [1.0, 0.06]),
            x_scale="jac",
            max_nfev=80,
        )
        if not result.success or np.linalg.matrix_rank(result.jac) < 2:
            return assumed("Swaption quotes do not identify a stable two-parameter fit.")
        model = iter(basket.vols(result.x))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return assumed("Swaption calibration failed. Check quote units and curve coverage.")

    fitted = tuple(
        replace(p, fitted=float(next(model))) if p.observed is not None else p for p in points
    )
    rmse = float(np.sqrt(np.mean(result.fun**2)))
    status = "Synthetic fit" if synthetic else "Market calibration"
    reason = "Physical ATM swaptions with annual fixed payments. Equal weight per quoted normal volatility."
    at_bound = bool(np.any(result.active_mask))
    if at_bound:
        reason += " A fitted parameter is at its bound."
    return HWFit(
        float(result.x[0]), float(result.x[1]), status, rmse, fitted, basis, reason, at_bound
    )
