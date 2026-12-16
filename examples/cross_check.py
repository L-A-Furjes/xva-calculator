"""Value a demo book a second time with separate code and compare the simulated charges.

Only quotes, contract terms, settings and Hull–White parameters come from the
library. Curves, FX volatility, paths, prices, margin calls and default weights
are written again here in the most direct way, with three time steps in every
business day. MVA and KVA are left out because they do not depend on the paths.

Agreement supports the implementation. Both sides share the model, so it says
nothing about the model itself.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import exp, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from xva_core.curves import Market, synthetic_market
from xva_core.domain import CSA, Book, Settings, Trade
from xva_core.engine.results import estimate
from xva_core.engine.valuation import value
from xva_core.portfolios import PRESETS, preset

Array = np.ndarray
CHARGES = ("CVA", "DVA", "FVA")
YEAR = 250  # Business days
# Each day has a row at its start, where margin is called, and two rows where a
# default can happen. Their mean age is 1/2 and the mean root of the age is 2/3,
# so a need that restarts at zero after each call is integrated without bias.
EARLY = (2 / 3 - sqrt(1 / 18)) ** 2
PER_DAY = 3


def loading(a: float, t: float | Array) -> Array:
    return (1 - np.exp(-a * np.asarray(t))) / a


def row_of(t: float) -> int:
    """Contract dates of the demo books all fall on a whole business day."""
    return PER_DAY * round(t * YEAR)


class Curve:
    """Discount factors or survival probabilities, linear in the log between pillars."""

    def __init__(self, times: Sequence[float], logs: Sequence[float]) -> None:
        self.times, self.logs = np.r_[0.0, times], np.r_[0.0, logs]
        self.slope = (self.logs[-1] - self.logs[-2]) / (self.times[-1] - self.times[-2])

    def __call__(self, t: float | Array) -> Array:
        beyond = np.maximum(np.asarray(t) - self.times[-1], 0)
        return np.exp(np.interp(t, self.times, self.logs) + self.slope * beyond)


def bootstrap(times: Sequence[float], gap: Callable[[Curve, int], float]) -> Curve:
    """Add one pillar at a time, each solving its own quote."""
    logs: list[float] = []
    for i, end in enumerate(times):

        def error(x: float, i: int = i) -> float:
            return gap(Curve(times[: i + 1], [*logs, x]), i)

        logs.append(brentq(error, -0.8 * end - 1, 0.1 * end, xtol=1e-15))
    return Curve(times, logs)


def ois_curve(times: Sequence[float], quotes: Sequence[float]) -> Curve:
    def gap(curve: Curve, i: int) -> float:
        ends = np.append(np.arange(1, np.ceil(times[i] - 1e-9)), times[i])
        annuity = np.diff(ends, prepend=0) @ curve(ends)
        return float(quotes[i] * annuity - (1 - curve(times[i])))

    return bootstrap(times, gap)


def credit_curve(
    times: Sequence[float], spreads: Sequence[float], recovery: float, usd: Curve
) -> Curve:
    """Integrate the protection leg and the accrual on default on a fine grid."""

    def gap(curve: Curve, i: int) -> float:
        grid = np.linspace(0, times[i], int(500 * times[i]) + 1)
        middle, defaults = (grid[1:] + grid[:-1]) / 2, -np.diff(curve(grid))
        ends = np.append(np.arange(0.25, times[i] - 1e-9, 0.25), times[i])
        starts = np.r_[0.0, ends[:-1]]
        accrued = middle - starts[np.searchsorted(ends, middle)]
        premium = ((ends - starts) * usd(ends)) @ curve(ends) + (accrued * usd(middle)) @ defaults
        return float(spreads[i] * premium - (1 - recovery) * (usd(middle) @ defaults))

    return bootstrap(times, gap)


@dataclass
class Model:
    usd: Curve
    eur: Curve
    spot: float
    rates: dict[str, tuple[float, float]]
    correlation: Array
    fx_times: list[float] = field(default_factory=list)
    fx_vols: list[float] = field(default_factory=list)
    options: dict[tuple[str, int], tuple[Array, Array]] = field(default_factory=dict)

    def fx_vol(self, t: float) -> float:
        return self.fx_vols[min(np.searchsorted(self.fx_times, t), len(self.fx_vols) - 1)]


def build_model(market: Market, settings: Settings) -> Model:
    quotes = {
        family: sorted((q.time, q.value) for q in market.quotes if q.family == family)
        for family in ("OIS_USD", "OIS_EUR", "FX_VOL")
    }
    usd, eur = (ois_curve(*zip(*quotes[f], strict=True)) for f in ("OIS_USD", "OIS_EUR"))
    s = settings
    model = Model(
        usd,
        eur,
        market.spot,
        {
            "USD": (market.usd_hw.a, market.usd_hw.sigma),
            "EUR": (market.eur_hw.a, market.eur_hw.sigma),
        },
        np.array([[1, s.rho_de, s.rho_dx], [s.rho_de, 1, s.rho_ex], [s.rho_dx, s.rho_ex, 1]]),
    )
    (a, sigma), (a_eur, sigma_eur) = model.rates.values()
    for expiry, quoted in quotes["FX_VOL"]:

        def gap(vol: float, expiry: float = expiry, quoted: float = quoted) -> float:
            times, vols = [*model.fx_times, expiry], [*model.fx_vols, vol]
            total = 0.0
            for begin, end, level in zip([0.0, *times], times, vols, strict=False):

                def variance(u: float, level: float = level) -> float:
                    w = np.array(
                        [
                            sigma * loading(a, expiry - u),
                            -sigma_eur * loading(a_eur, expiry - u),
                            level,
                        ]
                    )
                    return float(w @ model.correlation @ w)

                total += quad(variance, begin, end)[0]
            return total - quoted**2 * expiry

        vol = brentq(gap, 1e-4, 1, xtol=1e-13)
        model.fx_times.append(expiry)
        model.fx_vols.append(vol)
    return model


@dataclass
class Paths:
    time: Array
    factor: dict[str, Array]
    discount: dict[str, Array]
    spot: Array


def simulate(m: Model, horizon: float, count: int, seed: int) -> Paths:
    """Step both rate factors exactly and integrate them with the trapezoid rule."""
    rng = np.random.default_rng(seed)
    rows = row_of(horizon) + 1
    time = (np.arange(rows) // PER_DAY + np.resize([0, EARLY, 1 - EARLY], rows)) / YEAR
    steps = np.diff(time)
    (a, sigma), (b, eta) = m.rates.values()
    root = np.linalg.cholesky(m.correlation)
    x, y, log_fx, rate_x, rate_y = (np.zeros((rows, count)) for _ in range(5))
    dev_x = sigma * np.sqrt(loading(2 * a, steps))
    dev_y = eta * np.sqrt(loading(2 * b, steps))
    for k, dt in enumerate(steps, start=1):
        z = root @ rng.standard_normal((3, count // 2))
        z = np.concatenate([z, -z], axis=1)
        vol = m.fx_vol((time[k] + time[k - 1]) / 2)
        x[k] = x[k - 1] * exp(-a * dt) + dev_x[k - 1] * z[0]
        pull = m.correlation[1, 2] * eta * vol * float(loading(b, dt))
        y[k] = y[k - 1] * exp(-b * dt) - pull + dev_y[k - 1] * z[1]
        log_fx[k] = log_fx[k - 1] - vol**2 * dt / 2 + vol * sqrt(dt) * z[2]
        rate_x[k] = rate_x[k - 1] + dt * (x[k] + x[k - 1]) / 2
        rate_y[k] = rate_y[k - 1] + dt * (y[k] + y[k - 1]) / 2

    def account(curve: Curve, a: float, sigma: float, integral: Array) -> Array:
        convexity = (sigma * loading(a, time)) ** 2 / 2
        total = np.r_[0, np.cumsum((convexity[1:] + convexity[:-1]) / 2 * steps)]
        return curve(time)[:, None] * np.exp(-total[:, None] - integral)

    domestic = account(m.usd, a, sigma, rate_x)
    foreign = account(m.eur, b, eta, rate_y)
    spot = m.spot * foreign / domestic * np.exp(log_fx)
    return Paths(time, {"USD": x, "EUR": y}, {"USD": domestic, "EUR": foreign}, spot)


def bond(m: Model, currency: str, t: float, x: Array, end: float) -> Array:
    curve = m.usd if currency == "USD" else m.eur
    a, sigma = m.rates[currency]
    b = loading(a, end - t)
    variance = b * loading(a, t) ** 2 + b**2 * loading(2 * a, t)
    return curve(end) / curve(t) * np.exp(-b * x - sigma**2 / 2 * variance)


def payer_at_start(m: Model, trade: Trade, dates: Array, x: Array) -> Array:
    """Value at the swap's start of floating less fixed, per unit of principal."""
    result, previous = np.ones_like(x), trade.start
    for end in dates:
        coupon = trade.strike * (end - previous) + (end == dates[-1])
        result = result - coupon * bond(m, trade.currency, trade.start, x, end)
        previous = end
    return result


def option_table(m: Model, trade: Trade, dates: Array, t: float) -> tuple[Array, Array]:
    """Integrate the payoff over the factor at expiry, for a range of factors at t."""
    a, sigma = m.rates[trade.currency]
    side = 1 if trade.option == "Payer" else -1
    tau = trade.start - t
    z = np.linspace(-8, 8, 101)
    weights = np.exp(-(z**2) / 2) / sqrt(2 * pi) * (z[1] - z[0])
    width = 7 * sigma * sqrt(float(loading(2 * a, t))) + 0.004
    states = np.linspace(-width, width, 321)
    mean = states * exp(-a * tau) - (sigma * loading(a, tau)) ** 2 / 2
    later = mean[:, None] + sigma * sqrt(float(loading(2 * a, tau))) * z
    payoff = np.maximum(side * payer_at_start(m, trade, dates, later), 0) @ weights
    return states, payoff * bond(m, trade.currency, t, states, trade.start)


def option_marks(m: Model, trade: Trade, dates: Array, p: Paths) -> Array:
    factor = p.factor[trade.currency]
    marks = np.zeros((row_of(trade.start), factor.shape[1]))
    for k in range(len(marks)):
        # The table does not depend on the paths, so every batch can reuse it.
        if (trade.id, k) not in m.options:
            m.options[trade.id, k] = option_table(m, trade, dates, p.time[k])
        marks[k] = np.interp(factor[k], *m.options[trade.id, k])
    return marks


def price(m: Model, trade: Trade, p: Paths) -> tuple[Array, dict[int, Array]]:
    """USD marks after payment on every row, and the USD cash paid on each date."""
    marks, cash = np.zeros_like(p.spot), {}
    size = trade.notional * trade.direction
    if trade.product == "FX":
        last = row_of(trade.maturity)
        for k in range(last):
            eur = bond(m, "EUR", p.time[k], p.factor["EUR"][k], trade.maturity)
            usd = bond(m, "USD", p.time[k], p.factor["USD"][k], trade.maturity)
            marks[k] = size * (p.spot[k] * eur - trade.strike * usd)
        return marks, {last: size * (p.spot[last] - trade.strike)}

    currency = trade.currency
    fx = p.spot if currency == "EUR" else np.ones_like(p.spot)
    x, account = p.factor[currency], p.discount[currency]
    periods = round((trade.maturity - trade.start) / trade.frequency)
    dates = trade.start + trade.frequency * np.arange(1, periods + 1)
    first = row_of(trade.start)
    entered: float | Array = size
    if trade.product == "SWPT":
        marks[:first] = size * fx[:first] * option_marks(m, trade, dates, p)
        side = 1 if trade.option == "Payer" else -1
        entered = size * side * (side * payer_at_start(m, trade, dates, x[first]) > 0)
    begin = first
    for j, end in enumerate(dates):
        stop = row_of(end)
        for k in range(begin, stop):
            bonds = [bond(m, currency, p.time[k], x[k], d) for d in dates[j:]]
            floating = account[begin] / account[k] - bonds[-1]
            marks[k] = entered * fx[k] * (floating - trade.strike * trade.frequency * sum(bonds))
        coupon = account[begin] / account[stop] - 1 - trade.strike * trade.frequency
        cash[stop] = entered * fx[stop] * coupon
        begin = stop
    return marks, cash


def losses(
    marks: Array, cash: dict[int, Array], discount: Array, csa: CSA, last: int
) -> tuple[Array, Array, Array, Array]:
    """Discounted client loss, bank loss and funding need for a default on each row."""
    rows = np.flatnonzero(np.arange(last) % PER_DAY)
    today = discount[rows] * marks[rows]
    if not csa.margined:
        return rows, np.maximum(today, 0), np.maximum(-today, 0), np.maximum(today, 0)
    # A balance earns the overnight rate, so it is constant once discounted.
    held, balances = np.zeros(marks.shape[1]), {}
    every, lag = PER_DAY * csa.frequency_days, PER_DAY * csa.mpor_days
    for k in range(0, last, every):
        target = np.sign(marks[k]) * np.maximum(np.abs(marks[k]) - csa.threshold, 0)
        call = np.abs(target - held / discount[k]) >= csa.mta
        held = np.where(call, target * discount[k], held)
        balances[k] = held
    client, bank, funding = (np.empty_like(today) for _ in range(3))
    for i, k in enumerate(rows):
        close, vm, im = min(k + lag, last), balances[k // every * every], csa.im * discount[k]
        claim = discount[close] * marks[close]
        claim = claim + sum(discount[j] * paid for j, paid in cash.items() if k < j <= close)
        client[i] = np.maximum(claim - vm - im, 0)
        bank[i] = np.maximum(vm - claim - im, 0)
        funding[i] = np.maximum(today[i] - vm, 0)
    return rows, client, bank, funding


def charges(
    m: Model, book: Book, market: Market, settings: Settings, count: int, seed: int
) -> Array:
    """CVA, DVA and FVA of one batch, averaged within each antithetic pair."""
    s = settings
    p = simulate(m, max(t.maturity for t in book.trades), count, seed)
    bank = credit_curve(market.bank.times, market.bank.spreads, s.bank_recovery, m.usd)
    totals = np.zeros((3, count))
    for agreement in book.active:
        trades = [t for t in book.trades if t.netting_set == agreement.name]
        marks, cash = np.zeros_like(p.spot), {}
        for trade in trades:
            values, paid = price(m, trade, p)
            marks += values
            for k, amount in paid.items():
                cash[k] = cash.get(k, 0) + amount
        last = row_of(max(t.maturity for t in trades))
        rows, client_loss, bank_loss, need = losses(
            marks, cash, p.discount["USD"], agreement.csa, last
        )
        terms = dict(book.credits)[agreement.counterparty]
        spreads = [x + terms.spread_bp * 1e-4 for x in market.cpty.spreads]
        client = credit_curve(market.cpty.times, spreads, terms.recovery, m.usd)
        start = np.arange(len(rows)) / (2 * YEAR)
        end = start + 1 / (2 * YEAR)
        hazards = [np.log(c(start) / c(end)) for c in (client, bank)]
        alive = client(start) * bank(start) * -np.expm1(-sum(hazards)) / sum(hazards)
        totals[0] -= (1 - terms.recovery) * (alive * hazards[0]) @ client_loss
        totals[1] += (1 - s.bank_recovery) * (alive * hazards[1]) @ bank_loss
        totals[2] -= s.funding * (end - start) * alive @ need
    return (totals[:, : count // 2] + totals[:, count // 2 :]) / 2


def compare(
    name: str, paths: int, batch: int = 512, seed: int = 20_000
) -> list[tuple[str, float, float, float]]:
    """Return each charge with both values and their distance in combined standard errors."""
    market, settings = synthetic_market(), Settings(paths=paths)
    book = preset(name, market)
    model = build_model(market, settings)
    runs = [
        charges(model, book, market, settings, batch, seed + i)
        for i in range(max(1, round(paths / batch)))
    ]
    second = np.concatenate(runs, axis=1)
    engine = value(book, market, settings).pair_costs[:3]
    rows = []
    for charge, x, y in zip(CHARGES, engine, second, strict=True):
        a, b = estimate(x), estimate(y)
        # A perfectly offset book has no exposure and no sampling error.
        gap, se = a.mean - b.mean, float(np.hypot(a.se, b.se))
        rows.append((charge, a.mean, b.mean, gap / se if se else gap))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", choices=list(PRESETS), nargs="+")
    parser.add_argument("--paths", type=int, default=8192, help="Paths on each side")
    args = parser.parse_args()
    for name in args.book or ("Cross-asset", "Daily margin", "Rate options"):
        print(f"\n{name}, {args.paths:,} paths on each side, USD")
        print("            Engine    Second code    Gap / SE")
        for charge, engine, second, distance in compare(name, args.paths):
            print(f"{charge}  {engine:13,.0f}  {second:13,.0f}  {distance:+10.2f}", flush=True)


if __name__ == "__main__":
    main()
