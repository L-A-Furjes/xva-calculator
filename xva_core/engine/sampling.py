"""Batch reductions with exact empirical quantiles and antithetic error estimates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xva_core.domain import Trade
from xva_core.pricing import States, cashflows, price, schedule

from .grid import Array, Grid, PricingRows
from .results import Profile


def pair_mean(values: Array) -> Array:
    """The simulation orders each batch as (z, -z) along its last axis."""
    n = values.shape[-1] // 2
    return (values[..., :n] + values[..., n:]) * 0.5


class Pool:
    """Retain report-date positive paths for pooled quantiles, not midpoint matrices."""

    def __init__(self, grid: Grid, paths: int) -> None:
        self.grid = grid
        self.positive = np.empty((len(grid.nodes), paths))
        self.negative = np.zeros(len(grid.nodes))
        self.area = 0.0
        self.offset = 0

    def add(self, positive: Array, negative: Array) -> None:
        count = positive.shape[1]
        h = count // 2
        # Interleave the partners so that pairs stay adjacent across batches.
        rows = self.positive[:, self.offset : self.offset + count]
        rows[:, ::2] = positive[::2, :h]
        rows[:, 1::2] = positive[::2, h:]
        self.negative -= negative[::2].sum(axis=1)
        self.area += float(np.diff(self.grid.nodes) @ positive[1::2].sum(axis=1))
        self.offset += count

    def finish(self) -> Profile:
        if self.offset != self.positive.shape[1]:
            raise RuntimeError("Incomplete Monte Carlo batch.")
        pairs = (self.positive[:, ::2] + self.positive[:, 1::2]) * 0.5
        se = pairs.std(axis=1, ddof=1) / np.sqrt(pairs.shape[1])
        q95, q99 = np.quantile(self.positive, [0.95, 0.99], axis=1, overwrite_input=True)
        return Profile(
            self.grid.nodes,
            pairs.mean(axis=1),
            self.negative / self.offset,
            q95,
            q99,
            se,
            float(self.area / (self.offset * self.grid.nodes[-1])),
            self.offset // 2,
        )


@dataclass
class Marks:
    clean: Array
    payments: dict[int, Array]


class Revaluation:
    """Cache per-trade conditional marks and coupons for one batch across books."""

    def __init__(self, states: States, plans: dict[str, PricingRows]) -> None:
        self.states = states
        self.plans = plans
        self.stored = 0
        self.cache: dict[Trade, Marks] = {}

    def marks(self, trade: Trade) -> Marks:
        if trade not in self.cache:
            plan = self.plans[trade.netting_set]
            size = len(plan.indices) * self.states.spot.shape[1]
            while self.cache and self.stored + size > 12_000_000:
                self.stored -= self.cache.pop(next(iter(self.cache))).clean.size
            values = price(trade, self.states, indices=plan.indices)
            self.stored += size
            rows = plan.grid.locate(schedule(trade))
            coupons = cashflows(trade, self.states)
            self.cache[trade] = Marks(values, dict(zip(map(int, rows), coupons, strict=True)))
        return self.cache[trade]
