"""Common-scenario pre-trade analysis and the inverse bank quote."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

from xva_core.curves import Market
from xva_core.domain import Book, Settings, Trade
from xva_core.engine.credit import model_for
from xva_core.engine.results import Adjustments, Estimate, Result, estimate
from xva_core.engine.valuation import DEFAULT_SETTINGS, run_many
from xva_core.pricing import quotation


@dataclass(frozen=True)
class Deal:
    trade: Trade
    before: Result
    after: Result
    standalone: Result
    fair: float
    pv01: float
    uncertainty: Estimate

    @property
    def delta(self) -> Adjustments:
        return self.after.xva - self.before.xva

    @property
    def clean(self) -> float:
        return self.standalone.clean

    @property
    def adjusted(self) -> float:
        return self.clean + self.delta.total

    @property
    def benefit(self) -> float:
        """Shared-set effect including margin, funding and the internal capital charge."""
        return self.delta.total - self.standalone.xva.total

    @property
    def netting_benefit(self) -> float:
        """Unsecured CVA benefit attributable only to offsetting the new trade."""
        return self.after.unsecured_cva - self.before.unsecured_cva - self.standalone.unsecured_cva

    @property
    def ead_change(self) -> float:
        return self.after.ead - self.before.ead

    @property
    def peak_change(self) -> float:
        return self.after.profile.peak - self.before.profile.peak

    @property
    def unit(self) -> str:
        return "pips" if self.trade.product == "FX" else "bp"

    @property
    def shift(self) -> float:
        """The bank buys for direction +1. A negative xVA lowers its bid."""
        return self.trade.direction * self.delta.total / self.pv01

    @property
    def quote(self) -> float:
        """Break-even strike or option premium, for the adjustment at the ticket strike."""
        return self.fair + self.shift / 10000


def incremental(
    book: Book, trade: Trade, market: Market, settings: Settings = DEFAULT_SETTINGS
) -> Deal:
    """Value all three books together. Credit and CSA overrides must already be in book."""
    with_trade = book.with_trade(trade)
    standalone = replace(book, name="Standalone", trades=(trade,))
    before, after, alone = run_many((book, with_trade, standalone), market, settings)
    difference = (after.pair_costs - before.pair_costs).sum(axis=0)
    fair, unit_value = quotation(trade, model_for(market, settings))
    return Deal(trade, before, after, alone, fair, unit_value, estimate(difference))


@dataclass(frozen=True)
class Solution:
    quote: float
    residual: float
    iterations: int
    shift: float


def solve_quote(deal: Deal, tolerance: float = 0.5, max_iterations: int = 8) -> Solution:
    """Secant solve including changes to xVA, verification in USD, fail closed at jumps.

    A swaption premium settles today. It leaves every future exposure unchanged,
    so its indicative quote already is the solution.
    """
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Set a positive finite USD tolerance.")
    if deal.trade.product == "SWPT":
        return Solution(deal.quote, 0.0, 0, deal.shift)
    tolerance = min(tolerance, 0.01 * deal.pv01)
    original = deal.before
    old_strike = deal.trade.strike
    old_pv = deal.adjusted
    if abs(old_pv) <= tolerance:
        return Solution(old_strike, old_pv, 0, (old_strike - deal.fair) * 10000)
    strike = deal.quote
    for i in range(1, max_iterations + 1):
        trial = replace(deal.trade, strike=strike)
        tested = original.book.with_trade(trial)
        # Keep the original three-book grid even for off-cycle instruments.
        before, after = run_many((original.book, tested), original.market, original.settings)
        if before.run_id != original.run_id:
            raise ValueError("The quote solve requires the original simulation dates.")
        residual = after.trades[trial.id].clean + (after.xva - before.xva).total
        if abs(residual) <= tolerance:
            return Solution(strike, residual, i, (strike - deal.fair) * 10000)
        if abs(residual - old_pv) < 1e-12:
            break
        next_strike = strike - residual * (strike - old_strike) / (residual - old_pv)
        old_strike, old_pv, strike = strike, residual, next_strike
    raise ValueError(
        "No verified break-even quote at this precision. Check transfers near an MTA boundary."
    )
