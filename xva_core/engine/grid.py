"""Event times for pricing, exposure integration and common-scenario comparisons."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from xva_core.domain import CSA, EVENT_DECIMALS, Agreement, Book, Settings, Trade
from xva_core.pricing import schedule

Array = NDArray[np.float64]
Index = NDArray[np.intp]
BUSINESS_DAYS = 250
_AGE_TOLERANCE = 0.07


def rounded(values: Array) -> Array:
    """Canonicalise equal year fractions computed in different floating-point orders."""
    return np.round(values, EVENT_DECIMALS)


def _close_dates(observations: Array, csa: CSA, end: float) -> Array:
    return rounded(np.minimum(observations + csa.mpor_days / BUSINESS_DAYS, end))


def _midpoints(nodes: Array) -> Array:
    """Keep repeated bisection from moving an exact call by one grid tick."""
    mid = rounded((nodes[:-1] + nodes[1:]) / 2)
    # Only inserted quadrature points may snap to a call or half-day sample.
    half_days = np.rint(mid * (2 * BUSINESS_DAYS)) / (2 * BUSINESS_DAYS)
    return np.where(np.abs(half_days - mid) <= 1e-10, half_days, mid)


def _last_call(times: Array, frequency_days: int) -> Index:
    # The 11-decimal year clock separates two adjacent ticks by 2.5e-9 days.
    days = np.round(times * BUSINESS_DAYS, 9)
    return np.floor(days / frequency_days).astype(np.intp)


def call_times(observations: Array, csa: CSA, end: float) -> Array:
    """Only intervening calls with memory (non-zero MTA) need to be simulated."""
    if not csa.margined:
        return np.array([0.0])
    last = _last_call(observations[observations < end - 1e-10], csa.frequency_days)
    calls = np.arange(last[-1] + 1) if csa.mta else np.unique(last)
    return rounded(calls * csa.frequency_days / BUSINESS_DAYS)


def _misses_call_cycle(nodes: Array, days: int, end: float) -> bool:
    """Detect repeated sampling just after, or just before, a collateral transfer.

    Under full VM, a local diffusion's expected positive increment is proportional
    to the square root of the time since the last settled call. Compare midpoint
    quadrature on the actual event grid with the exact integral of this proxy.
    One midpoint per whole call cycle overstates it by 3 / sqrt(8) − 1 ≈ 6.1%.
    The 7% trigger screens larger distortions. It is not an xVA error bound.
    """
    live = nodes[nodes <= end + 1e-10]
    mid = _midpoints(live)
    calls = _last_call(mid, days) * days / BUSINESS_DAYS
    approx = np.diff(live) @ np.sqrt(np.maximum(mid - calls, 0.0))
    step = days / BUSINESS_DAYS
    count, stub = divmod(end, step)
    exact = (2 / 3) * (count * step**1.5 + stub**1.5)
    return bool(abs(approx - exact) > _AGE_TOLERANCE * exact)


def _margin_nodes(nodes: Array, regular: Array, calendars: dict[Agreement, float]) -> Array:
    """Resolve short MPORs and avoid sampling only settled calls for funding."""
    split = {
        (a.csa.frequency_days, end)
        for a, end in calendars.items()
        if a.csa.mpor_days < a.csa.frequency_days
    }
    pending = {(a.csa.frequency_days, end) for a, end in calendars.items()} - split
    refinements = 0
    while split or pending:
        if split:
            parts = [nodes]
            for days, end in split:
                step = days / BUSINESS_DAYS
                parts.append(np.arange(step, end - 1e-10, step))
                # Post-call report dates alone can miss all between-call risk.
                report = np.append(regular[regular < end], end)
                prior = np.unique(_last_call(report, days)).astype(float) * step
                parts.append(prior[prior > 0] - min(step / 2, 1 / BUSINESS_DAYS))
            nodes = np.unique(rounded(np.concatenate(parts)))
            split.clear()
        # Another agreement's calls can introduce new coincidences. Recheck
        # every remaining calendar whenever the shared nodes change.
        bad = {(d, end) for d, end in pending if _misses_call_cycle(nodes, d, end)}
        if not bad:
            break
        if refinements < 2:
            # Bisection often fixes coarse grids without forcing daily storage.
            width = np.diff(nodes)
            coarse = np.zeros(len(width), dtype=bool)
            for days, end in bad:
                coarse |= (nodes[:-1] < end - 1e-10) & (width > days / BUSINESS_DAYS + 1e-10)
            if np.any(coarse):
                mid = _midpoints(nodes)
                nodes = np.sort(np.concatenate([nodes, mid[coarse]]))
                refinements += 1
                continue
        # Once every call is a boundary, a smooth square-root segment remains
        # inside each interval and the proxy error cannot exceed 6.1%.
        split = bad
        pending -= bad
    return nodes


@dataclass(frozen=True)
class Grid:
    """Even evaluation rows are report dates. Odd rows are interval midpoints."""

    times: Array
    evaluations: Array
    rows: Index

    @property
    def nodes(self) -> Array:
        return self.evaluations[::2]

    @property
    def mid(self) -> Array:
        return self.evaluations[1::2]

    def locate(self, times: Array) -> Index:
        targets = rounded(times)
        rows = np.searchsorted(self.times, targets)
        if np.any(rows >= self.times.size) or not np.array_equal(self.times[rows], targets):
            raise ValueError("Missing pricing event on the shared simulation grid.")
        return rows

    def close(self, csa: CSA, end: float) -> Array:
        return _close_dates(self.evaluations, csa, end)

    def fingerprint(self, settings: Settings) -> str:
        data = self.times.astype("<f8").tobytes() + self.evaluations.astype("<f8").tobytes()
        data += f"{settings.seed}/{settings.paths}".encode()
        return hashlib.sha256(data).hexdigest()[:12]


def grid_for(books: tuple[Book, ...], settings: Settings, pillars: tuple[float, ...]) -> Grid:
    """Form the union of trade events, hazard knots and currency collateral dates."""
    trades: set[Trade] = {trade for book in books for trade in book.trades}
    if not trades:
        raise ValueError("Add at least one trade to run a portfolio valuation.")
    end = max(t.maturity for t in trades)
    regular = np.arange(0, end, 1 / settings.steps_per_year)
    events = [np.append(schedule(t), t.start) for t in trades]
    # A short forward can otherwise appear to have no tail risk at all.
    # Retain ex-payment settlement and sample the last full business day.
    events.append(np.array([t.maturity - min(1 / BUSINESS_DAYS, t.maturity / 2) for t in trades]))
    # A standalone view of a shorter trade must not alter a shared quote grid.
    calendars: dict[Agreement, float] = {}
    for book in books:
        for agreement in book.active:
            if agreement.csa.margined:
                members = book.for_set(agreement.name)
                maturity = max(t.maturity for t in members)
                calendars[agreement] = max(maturity, calendars.get(agreement, 0.0))
                # After a delivery or coupon VM can refer to a pre-payment mark.
                # Preserve the whole interval before the next possible transfer.
                payments = rounded(np.concatenate([schedule(t) for t in members]))
                days = agreement.csa.frequency_days
                first = np.ceil(np.round(payments * BUSINESS_DAYS, 9) / days)
                transfers = rounded(first * days / BUSINESS_DAYS)
                events.append(transfers[transfers < maturity])
    cuts = np.array([x for x in pillars if 0 < x < end])
    nodes = np.unique(rounded(np.concatenate([regular, cuts, *events])))
    nodes = _margin_nodes(nodes, regular, calendars)
    if np.min(np.diff(nodes)) < 1e-8:
        raise ValueError("Two events are almost identical. Use consistent year fractions.")
    mid = _midpoints(nodes)
    observations = np.sort(np.concatenate([nodes, mid]))
    extra = [observations]
    for agreement, maturity in calendars.items():
        csa = agreement.csa
        extra.append(call_times(observations, csa, maturity))
        extra.append(_close_dates(observations, csa, maturity))
    times = np.unique(np.concatenate(extra))
    return Grid(times, observations, np.searchsorted(times, observations))


@dataclass(frozen=True)
class PricingRows:
    """Map a set's pricing events to the shared simulation without changing any draws."""

    indices: Index
    grid: Grid


def pricing_rows(books: tuple[Book, ...], grid: Grid) -> dict[str, PricingRows]:
    """Union the dates actually used by each set across all compared books.

    A new trade can extend a set. A changed CSA can introduce a different
    last call or close-out date. Accrual starts and payments stay on the shared grid.
    """
    needed: dict[str, list[Index]] = {}
    for book in books:
        for agreement in book.active:
            rows = needed.setdefault(agreement.name, [grid.rows])
            if agreement.csa.margined:
                end = max(t.maturity for t in book.for_set(agreement.name))
                rows.append(grid.locate(call_times(grid.evaluations, agreement.csa, end)))
                rows.append(grid.locate(grid.close(agreement.csa, end)))

    plans = {}
    for name, parts in needed.items():
        indices = np.unique(np.concatenate(parts))
        local = Grid(grid.times[indices], grid.evaluations, np.searchsorted(indices, grid.rows))
        plans[name] = PricingRows(indices, local)
    return plans
