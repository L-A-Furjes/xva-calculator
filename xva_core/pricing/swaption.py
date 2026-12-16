"""European swaptions under one Hull–White factor, settled into the underlying swap.

A payer is a put, struck at par, on the fixed coupons plus principal. One factor
moves every bond the same way, so a single level of that factor at expiry
separates exercise from abandonment (Jamshidian, 1989). Each payment then has
its own Gaussian tail.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr

from xva_core.domain import Trade

from .rates import Array, Model, discount_factors, loading


class Exercise:
    """Price and exercise one unit of principal. The boundary is common to all paths."""

    def __init__(self, trade: Trade, dates: Array, model: Model) -> None:
        curve, self.a, self.sigma = model.rates(trade.currency)
        self.sign = 1.0 if trade.option == "Payer" else -1.0
        self.expiry = trade.start
        self.amounts = trade.strike * np.diff(dates, prepend=trade.start)
        self.amounts[-1] += 1.0
        self.loadings = loading(self.a, dates - trade.start)

        # Log bond prices at expiry are level - loading * x, as in Bonds.
        expiry = np.asarray(trade.start)
        shift = 0.5 * (self.sigma * loading(self.a, expiry)) ** 2
        half_var = 0.5 * self.sigma**2 * loading(2 * self.a, expiry)
        level = np.log(discount_factors(curve, dates) / discount_factors(curve, trade.start))
        level = level - self.loadings * (shift + self.loadings * half_var)

        # With a negative strike the coupons change side. The principal then has
        # the largest loading, so the log ratio still falls as rates rise.
        paid, owed = self.amounts > 0, self.amounts < 0
        paid_level = np.log(self.amounts[paid]) + level[paid]
        owed_level = np.append(0.0, np.log(-self.amounts[owed]) + level[owed])
        owed_loading = np.append(0.0, self.loadings[owed])

        def gap(x: float) -> float:
            bonds = logsumexp(paid_level - self.loadings[paid] * x)
            return float(bonds - logsumexp(owed_level - owed_loading * x))

        bound = 0.25
        while not gap(-bound) > 0 > gap(bound):
            bound *= 2
            if bound > 1e6:
                raise ValueError(f"{trade.id} has no exercise boundary. Check the strike.")
        self.boundary = float(brentq(gap, -bound, bound, xtol=1e-15))

    def decide(self, x: Array) -> Array:
        """One on the paths where the holder enters the swap at expiry, otherwise zero."""
        return np.asarray(self.sign * (x - self.boundary) > 0, dtype=float)

    def value(self, t: Array, x: Array, unit: Array, bonds: Iterable[Array]) -> Array:
        """Price before expiry from P(t, expiry) and each P(t, payment), in row order of t.

        Under the expiry-forward measure the factor is Gaussian. Changing numeraire
        to a payment bond lowers its mean by loading * deviation squared.
        """
        if not self.sigma:
            swap = unit - sum(c * bond for c, bond in zip(self.amounts, bonds, strict=True))
            return np.maximum(self.sign * swap, 0.0)
        tau = self.expiry - t
        deviation = self.sigma * np.sqrt(loading(2 * self.a, tau))[:, None]
        mean = np.exp(-self.a * tau)[:, None] * x
        mean -= 0.5 * (self.sigma * loading(self.a, tau))[:, None] ** 2
        d = (mean - self.boundary) / deviation
        result = unit * ndtr(self.sign * d)
        for amount, b, bond in zip(self.amounts, self.loadings, bonds, strict=True):
            result -= amount * bond * ndtr(self.sign * (d - b * deviation))
        result *= self.sign
        return np.asarray(result)


def normal_vol(premium: float, forward: float, strike: float, expiry: float, sign: float) -> float:
    """Bachelier volatility of a premium per unit of annuity. NaN without time value."""
    moneyness = sign * (forward - strike)

    def time_value(vol: float) -> float:
        s = vol * math.sqrt(expiry)
        d = abs(moneyness) / s
        density = math.exp(-0.5 * d * d) / math.sqrt(2 * math.pi)
        return s * density - abs(moneyness) * float(ndtr(-d))

    target = premium - max(moneyness, 0.0)
    if target <= 1e-14:
        return math.nan
    high = 0.01
    while time_value(high) < target:
        high *= 2
    return float(brentq(lambda vol: time_value(vol) - target, 1e-8, high, xtol=1e-15))
