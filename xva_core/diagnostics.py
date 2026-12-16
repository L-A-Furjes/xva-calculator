"""Numerical convergence and an exposure-dependent intensity stress for CVA only."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq
from scipy.special import exprel

from xva_core.domain import CSA, number
from xva_core.engine.credit import credit_curves
from xva_core.engine.grid import Array
from xva_core.engine.results import Adjustments, Estimate, Profile, Result, estimate
from xva_core.engine.valuation import run_many


def convergence(result: Result) -> tuple[Estimate, ...]:
    """Nested prefixes of whole antithetic pairs, all from the reported run."""
    n = result.settings.paths // 2
    sizes = sorted({n, *(2**i for i in range(5, n.bit_length()))})
    return tuple(estimate(result.pair_costs[:, :count].sum(axis=0)) for count in sizes)


@dataclass(frozen=True)
class WrongWay:
    base: float
    stressed: float
    beta: float
    max_survival_error: float
    by_name: dict[str, float]


def _hazard_increment(
    driver: Array, prior: Array, target: float, base: float, beta: float
) -> Array:
    """Calibrate an integrated intensity conditional on left-end information only."""
    sd = float(driver.std())
    if not base or not beta or sd < 1e-8:
        return np.full_like(driver, base)
    shape = np.exp(beta * np.clip((driver - driver.mean()) / sd, -3, 3))

    def error(level: float) -> float:
        return float(np.mean(prior * np.exp(-level * shape)) - target)

    if error(0.0) <= 1e-15:
        return np.zeros_like(driver)
    upper = 2 * base / float(shape.min()) + 1e-10
    return shape * brentq(error, 0, upper, xtol=1e-15)


def wrong_way(result: Result, beta: float = 0.6) -> WrongWay:
    """Stress CVA with name-level adapted hazard tilts. Preserve marginal survival.

    This is a reduced-form sensitivity experiment. It does not refit CDS PVs
    for stochastic rates or recalibrate the portfolio's transfer prices.
    """
    number("Wrong-way loading", beta, -2, 2)
    if len(result.names) * len(result.grid.mid) * result.settings.paths > 6_000_000:
        raise ValueError(
            "This diagnostic retains all paths. Reduce paths or the exposure frequency."
        )
    samples: dict[str, list[tuple[Array, Array]]] = defaultdict(list)

    def collect(name: str, driver: Array, discounted_loss: Array) -> None:
        samples[name].append((driver, discounted_loss))

    (base,) = run_many((result.book,), result.market, result.settings, collect=collect)
    if base.run_id != result.run_id:
        raise ValueError("Run this diagnostic on the original portfolio.")
    nodes = result.grid.nodes
    by_name = {}
    max_gap = 0.0
    for name, chunks in samples.items():
        cp, bank = credit_curves(result.market, dict(result.book.credits)[name], result.settings)
        drivers = np.concatenate([d for d, _ in chunks], axis=1)
        losses = np.concatenate([x for _, x in chunks], axis=1)
        sc, sb = cp.survival(nodes), bank.survival(nodes)
        if min(sc[-1], sb[-1]) <= 1e-13:
            raise ValueError("Survival too small for stable wrong-way calibration.")
        hc, hb = -np.diff(np.log(sc)), -np.diff(np.log(sb))
        prior = np.ones(result.settings.paths)
        cva = 0.0
        for k, driver in enumerate(drivers):
            tilt = _hazard_increment(driver, prior, float(sc[k + 1]), float(hc[k]), beta)
            cp_first = prior * sb[k] * tilt * exprel(-tilt - hb[k])
            cva -= (1 - cp.recovery) * float((losses[k] * cp_first).mean())
            prior *= np.exp(-tilt)
            max_gap = max(max_gap, abs(float(prior.mean() - sc[k + 1])))
        by_name[name] = cva
    return WrongWay(result.xva.cva, sum(by_name.values()), beta, max_gap, by_name)


@dataclass(frozen=True)
class TradeContribution:
    """Full portfolio less the portfolio excluding a position, on common paths."""

    solo: Profile
    xva: Adjustments
    uncertainty: Estimate
    peak: float
    ead: float


def trade_contribution(result: Result, trade_id: str) -> TradeContribution:
    """Compute non-additive marginal risk and standalone unsecured trade tails.

    Keep the entire book in the comparison to preserve every original grid event,
    even if the selected position is the only one with a particular payment date.
    """
    if trade_id not in result.trades:
        raise ValueError("Choose a trade in the current portfolio.")
    book = result.book
    trade = next(t for t in book.trades if t.id == trade_id)
    agreement = replace(book.agreement(trade.netting_set), csa=CSA())
    credit = dict(book.credits)[trade.counterparty]
    solo = replace(book.with_terms(agreement, credit), trades=(trade,))
    others = tuple(t for t in book.trades if t.id != trade_id)
    books = (book, solo, replace(book, trades=others)) if others else (book, solo)
    full, standalone, *rest = run_many(books, result.market, result.settings)
    if full.run_id != result.run_id:
        raise ValueError("Run trade attribution on the original portfolio grid.")
    xva, pairs, peak, ead = full.xva, full.pair_costs, full.profile.peak, full.ead
    if rest:
        other = rest[0]
        xva = xva - other.xva
        pairs = pairs - other.pair_costs
        peak -= other.profile.peak
        ead -= other.ead
    return TradeContribution(standalone.profile, xva, estimate(pairs.sum(axis=0)), peak, ead)
