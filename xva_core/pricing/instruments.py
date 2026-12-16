"""Contractual cash flows, par quotes and conditional bank-side USD marks."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from xva_core.domain import EVENT_DECIMALS, Trade, event_year

from .rates import TIME_TOL, Array, Bonds, Indices, Model, States, discount_factors
from .swaption import Exercise, normal_vol

# A 1 MiB temporary bond matrix fits in cache even with daily margin events.
_BLOCK_VALUES = 131_072


def schedule(trade: Trade) -> Array:
    """Return contractual payment times, including any final short period."""
    if trade.product == "FX":
        return np.array([trade.maturity], dtype=float)
    count = math.ceil((trade.maturity - trade.start) / trade.frequency)
    dates = trade.start + trade.frequency * np.arange(1, count)
    return np.append(dates[dates < trade.maturity - TIME_TOL], trade.maturity)


def _terms(trade: Trade, model: Model) -> tuple[float, float]:
    """Return the par strike and positive USD value of one full strike unit."""
    if trade.product == "FX":
        pd = float(discount_factors(model.usd, trade.maturity))
        pe = float(discount_factors(model.eur, trade.maturity))
        return model.spot * pe / pd, trade.notional * pd

    curve = model.rates(trade.currency)[0]
    dates = schedule(trade)
    df = discount_factors(curve, dates)
    annuity = float(np.diff(dates, prepend=trade.start) @ df)
    floating = float(discount_factors(curve, trade.start)) - df[-1]
    return float(floating / annuity), trade.usd_notional(model.spot) * annuity


def par_rate(trade: Trade, model: Model) -> float:
    """Fair fixed coupon in decimals or outright forward in USD per EUR.

    For a swaption this is the forward rate of the underlying swap.
    """
    return _terms(trade, model)[0]


def pv01(trade: Trade, model: Model) -> float:
    """Unsigned USD per coupon bp or FX pip at inception, keeping curves fixed."""
    return _terms(trade, model)[1] * 1e-4


def premium(trade: Trade, model: Model) -> float:
    """Value of a swaption to its holder today, per unit of notional."""
    dates = schedule(trade)
    curve = model.rates(trade.currency)[0]
    unit, *bonds = discount_factors(curve, np.append(trade.start, dates))[:, None, None]
    today = np.zeros((1, 1))
    value = Exercise(trade, dates, model).value(today[0], today, unit, bonds)
    return max(float(value[0, 0]), 0.0)


def implied_vol(trade: Trade, model: Model) -> float:
    """Normal volatility that reproduces a swaption premium. NaN without time value."""
    forward, annuity = _terms(trade, model)
    amount = premium(trade, model) * trade.usd_notional(model.spot) / annuity
    sign = 1.0 if trade.option == "Payer" else -1.0
    return normal_vol(amount, forward, trade.strike, trade.start, sign)


def quotation(trade: Trade, model: Model) -> tuple[float, float]:
    """Fair quote and the unsigned USD value of one bp or pip of that quote.

    A swap quotes its coupon and a forward its outright. A swaption quotes its
    premium as a share of notional, settled today.
    """
    if trade.product == "SWPT":
        return premium(trade, model), trade.usd_notional(model.spot) * 1e-4
    par, scale = _terms(trade, model)
    return par, scale * 1e-4


def clean_pv(trade: Trade, model: Model) -> float:
    """XVA-free USD inception PV. The initial accrued amount is zero."""
    if trade.product == "SWPT":
        return trade.direction * trade.usd_notional(model.spot) * premium(trade, model)
    par, scale = _terms(trade, model)
    return trade.direction * scale * (par - trade.strike)


def cashflows(trade: Trade, states: States) -> Array:
    """Signed USD payments, one row per contractual date in schedule order.

    A floating coupon compounds the overnight rate over its own period and is
    only known at payment. The USD equivalent of an EUR coupon uses spot at
    payment. Use these amounts only at settlement. A swaption pays the coupons
    of its swap on the paths where the holder exercised.
    """
    ends = schedule(trade)
    events = np.append(trade.start, ends)
    keys = np.round(events, EVENT_DECIMALS)
    rows = np.searchsorted(states.event_times, keys)
    if np.any(rows >= len(states.times)) or not np.array_equal(states.event_times[rows], keys):
        raise ValueError(f"{trade.id} requires every accrual and payment date for cash flows.")
    if trade.product == "FX":
        cash = states.spot[rows[1:]] - trade.strike
    else:
        cash = np.stack(
            [
                states.compounded(trade.currency, i, j)
                for i, j in zip(rows[:-1], rows[1:], strict=True)
            ]
        )
        cash -= 1.0
        cash -= trade.strike * np.diff(events)[:, None]
        if trade.currency == "EUR":
            cash *= states.spot[rows[1:]]
    if trade.product == "SWPT":
        exercise = Exercise(trade, ends, states.model)
        cash *= exercise.sign * exercise.decide(states.factor(trade.currency)[rows[0]])
    cash *= trade.direction * trade.notional
    return cash


def _accrual_row(trade: Trade, states: States, start: float) -> int:
    """Find the row where the running overnight compounding started."""
    key = event_year(start)
    row = int(np.searchsorted(states.event_times, key))
    if row == len(states.times) or states.event_times[row] != key:
        raise ValueError(f"{trade.id} requires its accrual start at {start:g}Y on the grid.")
    return row


def _swap(
    trade: Trade,
    states: States,
    rows: Indices,
    result: Array,
    before_payment: bool,
    accrued_only: bool,
) -> None:
    """Value the remaining coupons in notional units, with time-ordered rows."""
    dates = schedule(trade)
    times = states.event_times[rows]
    # At a payment date, the left limit contains the outgoing coupon and the
    # right limit starts the next period. Coupon dates never move to grid dates.
    stops = np.searchsorted(
        times, np.round(dates, EVENT_DECIMALS), side="right" if before_payment else "left"
    )

    bonds = Bonds(states, trade.currency, rows)
    begin = trade.start
    first = int(np.searchsorted(times, event_year(begin)))
    if first and not accrued_only:
        result[:first] = bonds.at(begin, first)

    for payment, stop in zip(dates, stops, strict=True):
        tau = payment - begin
        if stop and not accrued_only:
            # Future floating periods telescope. The terminal bond appears once.
            fixed = trade.strike * tau + (payment == trade.maturity)
            result[:stop] -= fixed * bonds.at(payment, stop)
        if first < stop:
            # Rolling the amount accrued so far at the overnight rate reproduces
            # the rest of the coupon. Its value today is therefore the growth to date.
            growth = states.compounded(
                trade.currency, _accrual_row(trade, states, begin), rows[first:stop]
            )
            if accrued_only:
                elapsed = np.clip(times[first:stop] - begin, 0, tau)
                result[first:stop] = growth - 1.0 - trade.strike * elapsed[:, None]
            else:
                result[first:stop] += growth
        first, begin = stop, payment
    if trade.currency == "EUR":
        result *= states.spot[rows]


def _swaption(
    trade: Trade,
    states: States,
    rows: Indices,
    result: Array,
    before_payment: bool,
    accrued_only: bool,
) -> None:
    """Value the option until expiry, then the swap on the paths that entered it."""
    dates = schedule(trade)
    exercise = Exercise(trade, dates, states.model)
    factor = states.factor(trade.currency)
    stop = int(np.searchsorted(states.event_times[rows], event_year(trade.start)))
    if stop and not accrued_only:
        live = rows[:stop]
        bonds = Bonds(states, trade.currency, live)
        payments = (bonds.at(t) for t in dates)
        result[:stop] = exercise.value(bonds.times, factor[live], bonds.at(trade.start), payments)
        if trade.currency == "EUR":
            result[:stop] *= states.spot[live]
    if stop < len(rows):
        # The holder decided once, on the factor seen at expiry.
        entered = exercise.decide(factor[_accrual_row(trade, states, trade.start)])
        _swap(trade, states, rows[stop:], result[stop:], before_payment, accrued_only)
        result[stop:] *= exercise.sign * entered


def _value(
    trade: Trade,
    states: States,
    indices: ArrayLike | None,
    before_payment: bool,
    accrued_only: bool,
) -> Array:
    if indices is None:
        rows = np.arange(len(states.times))
    else:
        rows = np.asarray(indices)
        if (
            rows.ndim != 1
            or (rows.size and rows.dtype.kind not in "iu")
            or np.any(rows < 0)
            or np.any(rows >= len(states.times))
        ):
            raise ValueError("Use a vector of valid simulation row indices.")
        rows = rows.astype(np.intp, copy=False)
    order = None
    if np.any(np.diff(rows) < 0):
        order = np.argsort(rows)
        rows = rows[order]
    values = np.zeros((len(rows), states.spot.shape[1]))
    # The payment jump and MPOR cash ledger must switch on the very same row.
    end = event_year(trade.maturity)
    live = int(
        np.searchsorted(states.event_times[rows], end, side="right" if before_payment else "left")
    )
    block_size = max(1, _BLOCK_VALUES // states.spot.shape[1])
    for start in range(0, live, block_size):
        span = slice(start, min(start + block_size, live))
        active = rows[span]
        if trade.product != "FX":
            value = _swap if trade.product == "IRS" else _swaption
            value(trade, states, active, values[span], before_payment, accrued_only)
        elif not accrued_only:
            values[span] = states.spot[active] * Bonds(states, "EUR", active).at(trade.maturity)
            values[span] -= trade.strike * Bonds(states, "USD", active).at(trade.maturity)
    values[:live] *= trade.direction * trade.notional
    if live and rows[0] == 0 and not accrued_only:
        # The analytic inception mark avoids subtracting two nearly equal legs
        # at a par strike. Every path has the same initial market.
        values[rows == 0] = clean_pv(trade, states.model)
    if not np.isfinite(values).all():
        raise ValueError(f"{trade.id} produced non-finite USD values. Check market units.")
    return values if order is None else values[np.argsort(order)]


def price(
    trade: Trade,
    states: States,
    *,
    indices: ArrayLike | None = None,
    before_payment: bool = False,
) -> Array:
    """Pathwise USD replacement value including accrual, ex-payment by default.

    Select event rows with indices. The mark uses only current factors and the
    interest compounded since the last coupon. Set before_payment=True for the
    left limit at payment or maturity.
    """
    return _value(trade, states, indices, before_payment, False)


def accrued(
    trade: Trade,
    states: States,
    *,
    indices: ArrayLike | None = None,
    before_payment: bool = False,
) -> Array:
    """Undiscounted signed USD net accrual. Subtract it to get a clean coupon mark."""
    return _value(trade, states, indices, before_payment, True)
