"""Illustrative internal capital base. No projected Basel computation is implied."""

from collections import defaultdict
from collections.abc import Mapping
from math import fsum

import numpy as np

from xva_core.capital import CapitalResult
from xva_core.domain import Trade, event_year
from xva_core.pricing import schedule

from .grid import Array, rounded


def ead_runoff(
    trades: tuple[Trade, ...], marks: Mapping[str, float], capital: CapitalResult, times: Array
) -> Array:
    """Assign today's EAD to economic schedules and run each share down linearly.

    Matching obligations are aggregated before taking absolute amounts. A pure
    fixed receipt can survive offsetting principals, so each weight also covers
    the positive clean value of its group. Weights only allocate a fixed total.
    """
    result = np.zeros_like(times, dtype=float)
    if capital.ead == 0:
        return result
    # Keep contractual maturity factors on both sides of the EAD cap.
    # Switching weights at the cap would introduce a jump in KVA.
    legs = {leg.trade_id: leg for leg in capital.legs}
    groups: dict[tuple[str, str, float, tuple[float, ...]], list[str]] = defaultdict(list)
    for t in trades:
        groups[(t.product, t.currency, event_year(t.start), tuple(rounded(schedule(t))))].append(
            t.id
        )
    sizes = []
    for (_, _, _, payments), ids in groups.items():
        # Net before multiplying by the common SF, exactly as in the
        # regulatory hedging set. Per-leg scaling can erase a rounding residual.
        amount = (
            abs(fsum(legs[k].effective_notional for k in ids)) * legs[ids[0]].supervisory_factor
        )
        mark = fsum(marks[k] for k in ids)
        sizes.append((payments[-1], max(amount, mark)))
    total = fsum(w for _, w in sizes)
    if not total:
        # A capped margined EAD can inherit a few ULPs from the alternative
        # maturity factors even when the contractual weights cancel exactly.
        gross = fsum(leg.notional_usd for leg in capital.legs)
        if capital.ead <= 32 * np.spacing(gross):
            return result
        raise ValueError("Positive EAD has no economic schedule to support a capital allocation.")
    for end, w in sizes:
        if w:
            result += (w / total) * np.maximum(1.0 - times / end, 0.0)
    return capital.ead * result
