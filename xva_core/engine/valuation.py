"""Value one or more books under the same USD pricing measure and random draws."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from math import fsum

import numpy as np

from xva_core.capital import CapitalResult, saccr, supervisory_deltas
from xva_core.curves import Market
from xva_core.domain import Agreement, Book, Credit, Settings, Trade
from xva_core.pricing import Model, clean_pv, par_rate, simulate

from .collateral import initial_vm, replacement, target, variation_margin
from .credit import Weights, credit_curves, model_for, weights
from .grid import Array, Grid, grid_for, pricing_rows
from .results import Adjustments, CostBasis, Result, SetResult, TradeRisk, estimate
from .runoff import ead_runoff
from .sampling import Pool, Revaluation, pair_mean

# Dedicated diagnostics may collect discounted losses and pre-default state by name.
DEFAULT_SETTINGS = Settings()
_MAX_QUANTILE_VALUES = 45_000_000
Collector = Callable[[str, Array, Array], None]


def _compensated_add(total: Array, amount: Array, error: Array) -> Array:
    """Track rounding lost to cancellation with the error-free TwoSum transform."""
    updated = total + amount
    increment = updated - total
    error += (total - (updated - increment)) + (amount - increment)
    return updated


@dataclass
class _TradeSums:
    clean: float
    positive: Array
    negative: Array
    cva: float = 0.0

    def finish(self, grid: Grid, paths: int) -> TradeRisk:
        avg = np.diff(grid.nodes) @ self.positive[1::2] / (paths * grid.nodes[-1])
        return TradeRisk(
            self.clean,
            self.positive[::2] / paths,
            self.negative / paths,
            self.cva / paths,
            float(avg),
        )


class _Set:
    def __init__(
        self,
        grid: Grid,
        trades: tuple[Trade, ...],
        agreement: Agreement,
        capital: CapitalResult,
        w: Weights,
        paths: int,
        risk_free: Array,
        mtms: dict[str, float],
    ) -> None:
        self.grid, self.trades, self.agreement = grid, trades, agreement
        self.capital, self.weights = capital, w
        self.end = max(t.maturity for t in trades)
        self.pool = Pool(grid, paths)
        self.basis = np.zeros((5, len(grid.mid)))
        self.pair_costs = np.empty((5, paths // 2))
        self.im = np.asarray(agreement.csa.im * (grid.evaluations < self.end - 1e-10), dtype=float)
        self.held = np.zeros(len(grid.nodes))
        self.posted = np.zeros(len(grid.nodes))
        self.unsecured_cva = 0.0
        # Deterministic IM and capital require no stochastic estimator of D(0,t).
        self.basis[3] = risk_free * self.im[1::2]
        self.basis[4] = risk_free * ead_runoff(trades, mtms, capital, grid.mid)
        self.pair_costs[3] = self.basis[3] @ w.im
        self.pair_costs[4] = self.basis[4] @ w.capital
        self.paths = paths

    def add(
        self, batch: Revaluation, raw: Array, cash: dict[int, Array], discount: Array, offset: int
    ) -> tuple[Array, Array, Array, Array]:
        plan = batch.plans[self.agreement.name]
        grid, csa = plan.grid, self.agreement.csa
        current = raw[grid.rows]
        if csa.margined:
            df = batch.states.discount[plan.indices]
            vm = variation_margin(raw, df, grid, csa, self.end)
            close = replacement(raw, df, grid, csa, self.end, cash)
        else:
            vm, close = np.zeros_like(current), current
        # Both posted and received IM are segregated. Only the defaulting
        # party's posting can absorb the non-defaulting party's loss.
        gap = close - vm
        positive = np.maximum(gap - self.im[:, None], 0.0)
        negative = np.maximum(-gap - self.im[:, None], 0.0)
        funding = np.maximum(current[1::2] - vm[1::2], 0.0)
        self.pool.add(positive, negative)
        self.held += np.maximum(vm[::2], 0).sum(axis=1)
        self.posted += np.maximum(-vm[::2], 0).sum(axis=1)
        w = self.weights
        self.unsecured_cva += float(w.cva @ (discount * np.maximum(current[1::2], 0)).sum(axis=1))
        section = slice(offset, offset + discount.shape[1] // 2)
        for k, (amount, weight) in enumerate(
            ((positive[1::2], w.cva), (negative[1::2], w.dva), (funding, w.funding))
        ):
            discounted = discount * amount
            self.basis[k] += discounted.sum(axis=1) / self.paths
            self.pair_costs[k, section] = pair_mean(weight @ discounted)
        return positive, negative, current, vm

    def finish(self) -> SetResult:
        basis = CostBasis(self.basis)
        return SetResult(
            self.agreement.counterparty,
            self.pool.finish(),
            basis.price(self.weights),
            self.unsecured_cva / self.paths,
            self.capital,
            basis,
            basis.contributions(self.weights),
            self.held / self.paths,
            self.posted / self.paths,
            self.im[::2],
        )


class _Portfolio:
    def __init__(
        self,
        book: Book,
        market: Market,
        settings: Settings,
        grid: Grid,
        model: Model,
        credits: dict[Credit, Weights],
    ) -> None:
        self.grid, self.book, self.settings, self.market = grid, book, settings, market
        paths = settings.paths
        self.aggregate, self.unsecured, self.gross = (Pool(grid, paths) for _ in range(3))
        self.trades: dict[str, _TradeSums] = {}
        self.sets: dict[str, _Set] = {}
        mtms = {t.id: clean_pv(t, model) for t in book.trades}
        forwards = {t.id: par_rate(t, model) for t in book.trades if t.product == "SWPT"}
        deltas = supervisory_deltas(book.trades, forwards)
        for t in book.trades:
            self.trades[t.id] = _TradeSums(
                mtms[t.id], np.zeros(len(grid.evaluations)), np.zeros(len(grid.nodes))
            )
        counts = Counter(a.counterparty for a in book.active)
        self.shared = {name: Pool(grid, paths) for name, count in counts.items() if count > 1}
        for a in book.active:
            trades = book.for_set(a.name)
            value = fsum(mtms[t.id] for t in trades)
            reg = saccr(trades, mtms, a.csa, market.spot, initial_vm(value, a.csa), deltas)
            terms = dict(book.credits)[a.counterparty]
            if terms not in credits:
                credits[terms] = weights(grid, *credit_curves(market, terms, settings), settings)
            self.sets[a.name] = _Set(
                grid, trades, a, reg, credits[terms], paths, market.usd.df(grid.mid), mtms
            )
        self.offset = 0
        self.batches = 0

    def add(self, batch: Revaluation, collect: Collector | None) -> None:
        states, rows = batch.states, self.grid.rows
        discount = states.discount[rows[1::2]]
        shape = (len(rows), states.spot.shape[1])
        pos, neg, up, un, gp, gn = (np.zeros(shape) for _ in range(6))
        by_name = {key: (np.zeros(shape), np.zeros(shape)) for key in self.shared}
        diagnostic: dict[str, tuple[Array, Array]] = {}

        for item in self.sets.values():
            local = batch.plans[item.agreement.name].grid
            raw = np.zeros((len(local.times), shape[1]))
            cash: dict[int, Array] = {}
            # Only MTA tests turn a sub-cent error into a discontinuous VM jump.
            # With one or two terms there is no intervening sum to compensate.
            error = np.zeros_like(raw) if item.agreement.csa.mta and len(item.trades) > 2 else None
            cash_error: dict[int, Array] = {}
            for position, trade in enumerate(item.trades):
                marks = batch.marks(trade)
                if not position:
                    raw[:] = marks.clean
                elif error is not None:
                    raw = _compensated_add(raw, marks.clean, error)
                else:
                    raw += marks.clean
                for index, cf in marks.payments.items():
                    if index not in cash:
                        cash[index] = cf
                    elif error is not None:
                        remainder = cash_error.setdefault(index, np.zeros_like(cf))
                        cash[index] = _compensated_add(cash[index], cf, remainder)
                    else:
                        cash[index] = cash[index] + cf
                individual = marks.clean[local.rows]
                plus, minus = np.maximum(individual, 0), np.maximum(-individual, 0)
                risk = self.trades[trade.id]
                risk.positive += plus.sum(axis=1)
                risk.negative -= minus[::2].sum(axis=1)
                risk.cva += float(item.weights.cva @ (plus[1::2] * discount).sum(axis=1))
                gp += plus
                gn += minus
            if error is not None:
                raw += error
                for index, correction in cash_error.items():
                    cash[index] += correction
            # Initial economic and regulatory transfers use one analytic mark.
            raw[0] = item.capital.mtm
            a, b, current, vm = item.add(batch, raw, cash, discount, self.offset)
            pos += a
            neg += b
            up += np.maximum(current, 0)
            un += np.maximum(-current, 0)
            cp = item.agreement.counterparty
            if cp in by_name:
                by_name[cp][0][:] += a
                by_name[cp][1][:] += b
            if collect is not None:
                exposure, losses = diagnostic.setdefault(
                    cp, (np.zeros_like(discount), np.zeros_like(discount))
                )
                # Adapted intensity driver at the *left* endpoint, before any MPOR.
                clean_mark, settled = current[:-1:2], vm[:-1:2]
                residual = clean_mark - settled
                csa = item.agreement.csa
                if csa.margined:
                    # At a target balance the exact unsecured mark is the
                    # clipped MTM. Do not standardise cancellation noise.
                    residual = np.where(
                        settled == target(clean_mark, csa.threshold),
                        np.clip(clean_mark, -csa.threshold, csa.threshold),
                        residual,
                    )
                exposure += np.maximum(residual - item.im[:-1:2, None], 0)
                losses += discount * a[1::2]
        for name, pool in self.shared.items():
            pool.add(*by_name[name])
        if collect is not None:
            for name, (driver, loss) in diagnostic.items():
                collect(name, driver, loss)

        self.aggregate.add(pos, neg)
        self.unsecured.add(up, un)
        self.gross.add(gp, gn)
        self.offset += shape[1] // 2
        self.batches += 1

    def finish(self) -> Result:
        paths = self.settings.paths
        trades = {key: risk.finish(self.grid, paths) for key, risk in self.trades.items()}
        sets = {key: item.finish() for key, item in self.sets.items()}
        names = {s.counterparty: s.profile for s in sets.values()}
        names.update({key: pool.finish() for key, pool in self.shared.items()})
        pairs = np.zeros((5, paths // 2))
        for item in self.sets.values():
            pairs += item.pair_costs
        xva = sum((s.xva for s in sets.values()), start=Adjustments())
        return Result(
            self.book,
            self.market,
            self.settings,
            self.grid,
            self.aggregate.finish(),
            self.unsecured.finish(),
            self.gross.finish(),
            trades,
            sets,
            names,
            pairs,
            xva,
            estimate(pairs.sum(axis=0)),
            estimate(pairs[0]),
            self.batches,
        )


def run_many(
    books: tuple[Book, ...],
    market: Market,
    settings: Settings = DEFAULT_SETTINGS,
    *,
    collect: Collector | None = None,
) -> tuple[Result, ...]:
    """Use one scenario set for before, after, standalone and agreement comparisons."""
    try:
        # Even finite individual marks may overflow a variance or a portfolio sum.
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _run_many(books, market, settings, collect)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError(
            "Valuation is outside numerical limits. Reduce the horizon or model volatility."
        ) from exc


def _run_many(
    books: tuple[Book, ...],
    market: Market,
    settings: Settings,
    collect: Collector | None,
) -> tuple[Result, ...]:
    if collect and len(books) != 1:
        raise ValueError("Collect one portfolio at a time.")
    model = model_for(market, settings)
    grid = grid_for(books, settings, market.cpty.times + market.bank.times)
    # Retain exact quantiles within a bounded allocation. If all books do not
    # fit together, replay the identical grid, seeds and batches in groups.
    capacity = _MAX_QUANTILE_VALUES // (len(grid.nodes) * settings.paths)
    groups: list[list[Book]] = [[]]
    used = 0
    for b in books:
        name_counts = Counter(a.counterparty for a in b.active)
        pools = 3 + len(b.active) + sum(n > 1 for n in name_counts.values())
        if pools > capacity:
            raise ValueError(
                "Exact quantile storage exceeds the memory budget. Reduce paths or the exposure frequency."
            )
        if used + pools > capacity:
            groups.append([])
            used = 0
        groups[-1].append(b)
        used += pools
    output: list[Result] = []
    for group in groups:
        output.extend(_value_group(tuple(group), market, settings, grid, model, collect))
    return tuple(output)


def _value_group(
    books: tuple[Book, ...],
    market: Market,
    settings: Settings,
    grid: Grid,
    model: Model,
    collect: Collector | None,
) -> tuple[Result, ...]:
    plans = pricing_rows(books, grid)
    rows = len(grid.times)
    credits: dict[Credit, Weights] = {}
    results = [_Portfolio(book, market, settings, grid, model, credits) for book in books]
    # Never key random streams on the number of trades or comparison books.
    size = min(1024, 1 << (max(2, 1_100_000 // rows).bit_length() - 1))
    for index, start in enumerate(range(0, settings.paths, size)):
        count = min(settings.paths - start, size)
        seed = settings.seed if index == 0 else (settings.seed + (index << 32))
        batch = Revaluation(simulate(model, grid.times, count, seed), plans)
        for result in results:
            result.add(batch, collect)
        del batch
    return tuple(result.finish() for result in results)


def value(book: Book, market: Market, settings: Settings = DEFAULT_SETTINGS) -> Result:
    """Return economic, exposure and regulatory metrics for one portfolio."""
    return run_many((book,), market, settings)[0]
