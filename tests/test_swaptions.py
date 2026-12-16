"""Swaption prices, exercise on simulated paths, premiums and the supervisory delta."""

from dataclasses import dataclass, replace
from math import exp, expm1, nan, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from xva_core.capital import saccr, supervisory_deltas
from xva_core.curves.swaptions import hw_normal_vol
from xva_core.deal import incremental, solve_quote
from xva_core.domain import CSA, Agreement, Book, Credit, Settings, Trade
from xva_core.engine.credit import model_for
from xva_core.engine.valuation import value
from xva_core.portfolios import preset
from xva_core.pricing import (
    Model,
    accrued,
    cashflows,
    clean_pv,
    implied_vol,
    par_rate,
    premium,
    price,
    schedule,
    simulate,
)


@dataclass(frozen=True)
class Sloped:
    level: float

    def df(self, t):
        t = np.asarray(t)
        return np.exp(-self.level * t - 0.0008 * t**2)


MODEL = Model(Sloped(0.028), Sloped(0.011), 1.12)
PAYER = Trade("S1", "SWPT", "Example", "A", "USD", 10e6, 6, 0.035, 1, 0.5, 1, "Payer")
EUR_RECEIVER = replace(
    PAYER, currency="EUR", maturity=3.4, strike=0.012, start=0.75, option="Receiver"
)
GRID = np.unique(np.round([*np.arange(0, 6.01, 1 / 12), 3.25, 3.4, 0.996], 11))


def quadrature(trade: Trade, model: Model) -> float:
    """Integrate the payoff at expiry under the forward measure, without a boundary."""
    curve, a, sigma = model.rates(trade.currency)
    z, step = np.linspace(-9, 9, 200_001, retstep=True)

    def loading(a: float, t: float) -> float:
        return -expm1(-a * t) / a if a else t

    deviation = sigma * sqrt(loading(2 * a, trade.start))
    swap, previous = np.ones_like(z), trade.start
    for date in schedule(trade):
        s = deviation * loading(a, date - trade.start)
        bond = curve.df(date) / curve.df(trade.start) * np.exp(-s * z - s**2 / 2)
        swap -= (trade.strike * (date - previous) + (date == trade.maturity)) * bond
        previous = date
    payoff = np.maximum(swap if trade.option == "Payer" else -swap, 0)
    weights = np.exp(-(z**2) / 2) / sqrt(2 * np.pi) * step
    return float(curve.df(trade.start) * payoff @ weights)


@pytest.mark.parametrize("option", ["Payer", "Receiver"])
@pytest.mark.parametrize(
    "terms",
    [
        {},
        {"currency": "EUR", "strike": 0.02, "maturity": 12.3, "start": 5, "frequency": 1},
        {"currency": "EUR", "strike": -0.004, "maturity": 2.25, "start": 0.25, "frequency": 0.25},
        {"strike": 0.0, "maturity": 1.5, "start": 1 / 12, "frequency": 1 / 12},
        {"strike": 0.09, "maturity": 30, "start": 10},
        {"strike": 1.0, "maturity": 2, "start": 1},
        {"strike": -0.5, "maturity": 2, "start": 1},
    ],
)
def test_premium_against_quadrature(option, terms):
    trade = replace(PAYER, option=option, **terms)
    for model in (MODEL, replace(MODEL, a_usd=0, a_eur=0, sigma_eur=0.02)):
        assert premium(trade, model) == pytest.approx(quadrature(trade, model), abs=2e-9)
        sold = replace(trade, direction=-1)
        assert clean_pv(sold, model) == -clean_pv(trade, model)


def test_premium_against_quantlib():
    ql = pytest.importorskip("QuantLib")
    settings = ql.Settings.instance()
    saved = settings.evaluationDate
    today = ql.Date(2, ql.March, 2026)
    count, calendar = ql.Actual365Fixed(), ql.NullCalendar()
    dates = [today + 365 * years for years in range(1, 8)]
    try:
        settings.evaluationDate = today
        dfs = [float(MODEL.usd.df(t)) for t in range(8)]
        curve = ql.YieldTermStructureHandle(ql.DiscountCurve([today, *dates], dfs, count))
        index = ql.IborIndex(
            "Reference",
            ql.Period(365, ql.Days),
            0,
            ql.USDCurrency(),
            calendar,
            ql.Unadjusted,
            False,
            count,
            curve,
        )
        coupons = ql.Schedule(dates[1:], calendar, ql.Unadjusted)
        engine = ql.JamshidianSwaptionEngine(
            ql.HullWhite(curve, MODEL.a_usd, MODEL.sigma_usd), curve
        )
        for option, side in (("Payer", ql.Swap.Payer), ("Receiver", ql.Swap.Receiver)):
            for strike in (0.02, 0.035, 0.05):
                swap = ql.VanillaSwap(
                    side, 10e6, coupons, strike, count, coupons, index, 0.0, count
                )
                benchmark = ql.Swaption(swap, ql.EuropeanExercise(dates[1]))
                benchmark.setPricingEngine(engine)
                trade = replace(
                    PAYER, start=2, maturity=7, frequency=1, strike=strike, option=option
                )
                assert clean_pv(trade, MODEL) == pytest.approx(benchmark.NPV(), rel=1e-7)
    finally:
        settings.evaluationDate = saved


def test_at_the_money_volatility_agrees_with_the_calibration(demo_market):
    model = model_for(demo_market, Settings())
    for currency, curve, fit in (
        ("USD", demo_market.usd, demo_market.usd_hw),
        ("EUR", demo_market.eur, demo_market.eur_hw),
    ):
        for point in fit.points:
            trade = replace(
                PAYER,
                currency=currency,
                start=point.expiry,
                maturity=point.expiry + point.tenor,
                frequency=1,
            )
            trade = replace(trade, strike=par_rate(trade, model))
            expected = hw_normal_vol(curve, point.expiry, point.tenor, fit.a, fit.sigma)
            assert implied_vol(trade, model) == pytest.approx(expected, rel=1e-9)
            assert point.fitted == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("trade", [PAYER, EUR_RECEIVER])
def test_payer_less_receiver_is_the_forward_swap_on_every_path(trade):
    states = simulate(MODEL, GRID, 64, 91)
    payer, receiver = (replace(trade, option=x) for x in ("Payer", "Receiver"))
    swap = replace(trade, product="IRS", option="")
    tolerance = 2e-15 * trade.notional * len(schedule(trade))
    for left_limit in (False, True):
        assert_allclose(
            price(payer, states, before_payment=left_limit)
            - price(receiver, states, before_payment=left_limit),
            price(swap, states, before_payment=left_limit),
            atol=20 * tolerance,
        )
    after = np.searchsorted(GRID, trade.start)
    interest = accrued(payer, states) - accrued(receiver, states)
    assert not interest[:after].any()
    assert_array_equal(interest[after:], accrued(swap, states)[after:])
    paid = cashflows(payer, states) - cashflows(receiver, states)
    assert_array_equal(paid, cashflows(swap, states))
    # Each path carries one of the two swaps and never both.
    assert not (cashflows(payer, states) * cashflows(receiver, states)).any()


@pytest.mark.parametrize("trade", [PAYER, EUR_RECEIVER])
def test_discounted_value_stays_a_martingale_through_exercise(trade):
    states = simulate(MODEL, GRID, 40_000, 11)
    marks, paid = price(trade, states), cashflows(trade, states)
    rows = np.searchsorted(GRID, np.round(schedule(trade), 11))
    for t in (trade.start / 2, trade.start, trade.start + 1, trade.maturity):
        k = int(np.searchsorted(GRID, round(t, 11)))
        total = marks[k] * states.discount[k]
        for row, cash in zip(rows, paid, strict=True):
            if row <= k:
                total = total + cash * states.discount[row]
        pairs = (total[:20_000] + total[20_000:]) / 2
        error = pairs.std(ddof=1) / sqrt(len(pairs))
        assert abs(pairs.mean() - clean_pv(trade, MODEL)) < 3.5 * error


def test_exercise_uses_only_the_factor_seen_at_expiry():
    states = simulate(MODEL, GRID, 32, 5)
    expiry = int(np.searchsorted(GRID, PAYER.start))
    marks, paid = price(PAYER, states), cashflows(PAYER, states)
    swap = price(replace(PAYER, product="IRS", option=""), states)
    entered = swap[expiry] > 0
    assert 0 < entered.sum() < 32
    # The option turns into its payoff, and a lapsed option never comes back.
    assert_allclose(marks[expiry], np.maximum(swap[expiry], 0), atol=1e-7)
    assert_array_equal(marks[expiry:] != 0, np.where(entered, swap[expiry:] != 0, False))
    assert_array_equal((paid != 0).any(axis=0), entered)
    # An option value approaches the payoff in the last days and needs no later state.
    assert np.abs(marks[expiry - 1] - marks[expiry]).max() < 0.02 * PAYER.notional
    poisoned = replace(states, x_usd=states.x_usd.copy(), discount=states.discount.copy())
    poisoned.x_usd[expiry:] = poisoned.discount[expiry:] = np.nan
    assert_array_equal(price(PAYER, poisoned, indices=range(expiry)), marks[:expiry])


def test_no_volatility_leaves_the_intrinsic_value():
    still = replace(MODEL, sigma_usd=0, sigma_eur=0)
    states = simulate(still, GRID, 4, 3)
    for strike in (0.01, 0.05):
        for option in ("Payer", "Receiver"):
            trade = replace(PAYER, strike=strike, option=option)
            swap = clean_pv(replace(trade, product="IRS", option=""), still)
            intrinsic = max(swap if option == "Payer" else -swap, 0)
            assert clean_pv(trade, still) == pytest.approx(intrinsic, abs=1e-6)
            assert np.isnan(implied_vol(trade, still))
            exercised = price(trade, states)[int(np.searchsorted(GRID, 1))]
            assert bool(exercised.any()) is (intrinsic > 0)


@pytest.mark.parametrize(
    "change",
    [{"option": ""}, {"option": "Call"}, {"start": 0}, {"product": "IRS"}, {"strike": 1.5}],
)
def test_terms_must_describe_one_option(change):
    with pytest.raises(ValueError):
        replace(PAYER, **change)
    assert [replace(PAYER, direction=s).side for s in (1, -1)] == ["Buy payer", "Sell payer"]


def test_basel_cre99_example_with_the_swaption():
    """CRE99.22–38 and 99.83–87, all three trades. Tables use USD thousands."""
    trades = [
        Trade("A", "IRS", "Acorn", "Net", "USD", 10e6, 10, 0.03, 1),
        Trade("B", "IRS", "Acorn", "Net", "USD", 10e6, 4, 0.03, -1),
        Trade("C", "SWPT", "Acorn", "Net", "EUR", 5e6, 11, 0.05, 1, 1, 1, "Receiver"),
    ]
    marks = {"A": 30_000, "B": -20_000, "C": 50_000}
    deltas = supervisory_deltas(trades, {"C": 0.06})
    assert (deltas["A"], deltas["B"]) == (1, -1)
    assert round(deltas["C"], 4) == -0.2694
    r = saccr(trades, marks, CSA(), 1.0, 0, deltas)
    option = r.legs[2]
    assert round(option.duration, 2) == 7.49 and option.maturity_factor == 1
    assert round(option.adjusted_notional / 1e3) == 37_428
    assert [round(h.buckets[2] / 1e3) for h in r.hedging_sets] == [78_694, -10_083]
    assert r.rc == 60_000
    assert round(r.ead / 1e3) == 569
    margined = saccr(trades, marks, CSA(True, frequency_days=5), 1.0, 60_000, deltas)
    assert margined.mpor_days == 14
    assert round(margined.legs[2].effective_notional / 1e3) == -3_579


def test_supervisory_delta_signs_and_shift_for_low_rates():
    sides = [
        replace(PAYER, id=f"{option}{side}", option=option, direction=side)
        for option in ("Payer", "Receiver")
        for side in (1, -1)
    ]
    d = supervisory_deltas(sides, {t.id: 0.035 for t in sides})
    assert d["Payer1"] == -d["Payer-1"] > 0.5 and d["Receiver1"] == -d["Receiver-1"] < 0
    # A payer less a receiver is the forward swap, with a delta of one.
    assert d["Payer1"] - d["Receiver1"] == pytest.approx(1)

    # One EUR forward below 0.10% moves every EUR option and no USD one.
    low = replace(PAYER, id="Low", currency="EUR", strike=0.002)
    other = replace(PAYER, id="Other", currency="EUR")
    forwards = {"Low": -0.004, "Other": 0.03, "S1": 0.03}
    both = supervisory_deltas([low, other, PAYER], forwards)
    alone = supervisory_deltas([other, PAYER], forwards)
    assert both["S1"] == alone["S1"] and both["Other"] != alone["Other"]
    shifted = replace(other, strike=other.strike + 0.005)
    assert both["Other"] == pytest.approx(supervisory_deltas([shifted], {"Other": 0.035})["Other"])
    assert 0 < both["Low"] < 0.5
    for forwards in ({}, {"S1": nan}):
        with pytest.raises(ValueError, match="Forward swap rate for S1"):
            supervisory_deltas([PAYER], forwards)
    with pytest.raises(ValueError, match="Forward swap rate"):
        saccr([PAYER], {"S1": 0.0}, CSA(), 1.1, 0)
    with pytest.raises(ValueError, match="supervisory delta"):
        saccr([PAYER], {"S1": 0.0}, CSA(), 1.1, 0, {})


def test_a_premium_is_the_adjusted_value_of_the_option(cross, demo_market, fast):
    bought = replace(PAYER, counterparty="Aster Metals", netting_set="AST-01", notional=25e6)
    for side in (1, -1):
        d = incremental(cross, replace(bought, direction=side), demo_market, fast)
        size = bought.notional
        assert d.unit == "bp" and d.pv01 == size * 1e-4
        assert d.fair * size == pytest.approx(side * d.clean)
        # The bank breaks even on a purchase at its adjusted value. A seller asks for more.
        assert d.quote * size == pytest.approx(side * d.adjusted)
        s = solve_quote(d)
        assert (s.quote, s.shift, s.iterations, s.residual) == (d.quote, d.shift, 0, 0)


def test_a_sold_option_has_no_exposure_before_expiry(demo_market):
    settings = Settings(paths=512, steps_per_year=4)
    sold = replace(PAYER, direction=-1)
    book = Book("Sale", (sold,), (Agreement("A", "Example"),), (("Example", Credit()),))
    r = value(book, demo_market, settings)
    before = r.profile.times < sold.start - 1e-9
    assert not r.profile.pfe99[before].any() and (r.profile.ene[before] < 0).all()
    assert r.profile.peak > 0 and r.xva.cva < 0 < r.xva.dva
    leg = r.sets["A"].capital.legs[0]
    assert leg.delta < 0 and leg.bucket == 3
    assert leg.duration == pytest.approx((exp(-0.05) - exp(-0.3)) / 0.05)


def test_option_book_keeps_its_terms_and_gains_from_volatility(demo_market, fast):
    book = preset("Rate options", demo_market)
    r = value(book, demo_market, fast)
    up = value(book, demo_market, replace(fast, sigma_usd=demo_market.usd_hw.sigma * 1.1))
    for t in book.trades:
        gain = up.trades[t.id].clean - r.trades[t.id].clean
        usd_option = t.product == "SWPT" and t.currency == "USD"
        assert (gain * t.direction > 0) if usd_option else gain == pytest.approx(0, abs=1e-6)
