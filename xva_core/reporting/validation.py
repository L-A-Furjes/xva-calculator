"""Verify provenance and consistency before serialising any report data."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from xva_core.deal import Deal
from xva_core.engine.results import Result
from xva_core.risk import Impact


def validate_report(
    result: Result,
    deal: Deal | None,
    stresses: Sequence[Impact],
    sensitivities: Sequence[Impact],
    *,
    format_name: str,
) -> None:
    """Require public inputs and optional analyses tied to the selected valuation."""
    impacts = (*stresses, *sensitivities)
    views = (deal.before, deal.after, deal.standalone) if deal else ()
    if (
        result.market.private
        or any(view.market.private for view in views)
        or any(item.private for item in impacts)
    ):
        raise ValueError(f"{format_name} export is available only for Synthetic Demo.")
    if impacts:
        grid, valuation = result.run_id, result.valuation_id
        if any(item.run_id != grid or item.valuation_id != valuation for item in impacts):
            raise ValueError("Run risk on the current portfolio before exporting.")
    if deal:
        # A proposed ticket may add grid dates or revise a CSA and credit terms.
        # Those terms and common scenarios must apply to all three ticket views.
        base = deal.before.book
        if (
            base.trades != result.book.trades
            or any(
                v.market != result.market
                or v.settings != result.settings
                or v.run_id != deal.before.run_id
                for v in views
            )
            or deal.after.book != base.with_trade(deal.trade)
            or deal.standalone.book
            != replace(base, name=deal.standalone.book.name, trades=(deal.trade,))
        ):
            raise ValueError("Reprice the ticket on the current portfolio before exporting.")
