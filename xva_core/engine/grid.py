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


def _split_short_mpor(nodes: Array, regular: Array, calendars: dict[Agreement, float]) -> Array:
    """Make every call a boundary when the MPOR is shorter than the call cycle."""
    parts = [nodes]
    for agreement, end in calendars.items():
        days = agreement.csa.frequency_days
        if agreement.csa.mpor_days >= days:
            continue
        step = days / BUSINESS_DAYS
        parts.append(np.arange(step, end - 1e-10, step))
        # Post-call report dates alone can miss all between-call risk.
        report = np.append(regular[regular < end], end)
        prior = np.unique(_last_call(report, days)).astype(float) * step
        parts.append(prior[prior > 0] - min(step / 2, 1 / BUSINESS_DAYS))
    return np.unique(rounded(np.concatenate(parts)))


def _evaluation_points(nodes: Array, calendars: dict[Agreement, float]) -> Array:
    """Interval midpoints, moved to representative moments of every margin cycle.

    Under full VM the funding need of a local diffusion grows like the square root
    of the time since the last call. Close-out losses add the MPOR to that time and
    are almost linear in it. Regular midpoints can fall mostly just after, or just
    before, a call. Each one moves by at most half a cycle to keep the running
    integrals of the phase within the cycle, and of its root, near their exact values.
    """
    mid = _midpoints(nodes)
    cycles = sorted({(a.csa.frequency_days, end) for a, end in calendars.items()})
    if not cycles:
        return mid
    days, ends = np.array(cycles, dtype=float).T
    edges = np.round(nodes * BUSINESS_DAYS, 9)
    calls, since = np.divmod(edges[:, None], days)
    phase = since / days
    areas = np.stack(((calls + phase**2) / 2, (calls + phase**1.5) * 2 / 3))
    exact = np.diff(days * areas, axis=1)
    error = np.zeros((2, len(days)))
    tick = days[0] / 18
    for i, width in enumerate(np.diff(edges)):
        live = nodes[i] < ends - 1e-10
        if not live.any():
            break
        centre = mid[i] * BUSINESS_DAYS
        reach = min(0.4 * width, days[live].max() / 2)
        first, last = np.ceil((centre - reach) / tick), np.floor((centre + reach) / tick)
        options = np.arange(first, last + 1) * tick if first <= last else np.array([centre])
        phase = np.round(options, 9)[:, None] % days / days
        errors = error[:, None] + width * np.stack((phase, np.sqrt(phase))) - exact[:, i, None]
        # A uniform phase regresses on its root with slope 6/5. Penalise the root
        # first, then the part of the phase that it leaves unexplained.
        cost = 2 * errors[1] ** 2 + (errors[0] - 1.2 * errors[1]) ** 2
        best = int(np.argmin(np.round(cost[:, live].sum(axis=1), 9)))
        error = errors[:, best]
        mid[i] = rounded(options[best] / BUSINESS_DAYS)
    return mid


@dataclass(frozen=True)
class Grid:
    """Even evaluation rows are report dates. Odd rows are the points between them."""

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
    nodes = _split_short_mpor(nodes, regular, calendars)
    if np.min(np.diff(nodes)) < 1e-8:
        raise ValueError("Two events are almost identical. Use consistent year fractions.")
    mid = _evaluation_points(nodes, calendars)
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
