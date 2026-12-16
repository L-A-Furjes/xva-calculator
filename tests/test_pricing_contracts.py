"""Contractual and information-set checks for the conditional USD pricer."""

from dataclasses import dataclass, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from xva_core.domain import Trade
from xva_core.pricing import (
    Model,
    accrued,
    cashflows,
    clean_pv,
    par_rate,
    price,
    pv01,
    schedule,
    simulate,
)


@dataclass(frozen=True)
class Sloped:
    level: float

    def df(self, t):
        t = np.asarray(t)
        return np.exp(-self.level * t - 0.001 * t**2)


MODEL = Model(Sloped(0.026), Sloped(-0.006), 1.15)
PAYER = Trade("R1", "IRS", "Example", "A", "USD", 20e6, 2.25, 0.025, 1)
EUR_PAYER = replace(PAYER, currency="EUR", strike=-0.002, start=0.25)
FORWARD = Trade("F1", "FX", "Example", "A", "EUR", 14e6, 1.75, 1.2, 1)
GRID = np.arange(0, 2.625, 0.125)


@pytest.mark.parametrize("trade", [PAYER, EUR_PAYER, FORWARD])
def test_par_opposites_and_strike_units(trade):
    """Check signs, independently computed forwards, notionals and BPV."""
    if trade.product == "FX":
        price_unit = MODEL.usd.df(trade.maturity)
        fair = MODEL.spot * MODEL.eur.df(trade.maturity) / price_unit
    else:
        curve = MODEL.usd if trade.currency == "USD" else MODEL.eur
        times = np.arange(trade.start, trade.maturity, trade.frequency)
        ends = np.append(times[1:], trade.maturity)
        annuity = (ends - times) @ curve.df(ends)
        fair = np.sum(curve.df(times) - curve.df(ends)) / annuity
        price_unit = annuity * (MODEL.spot if trade.currency == "EUR" else 1)
    assert par_rate(trade, MODEL) == pytest.approx(fair, abs=1e-14)
    par = replace(trade, strike=float(fair))
    states = simulate(MODEL, GRID, 24, 11)
    assert abs(clean_pv(par, MODEL)) < 1e-7
    assert_allclose(price(par, states)[0], 0, atol=1e-7)
    assert_allclose(price(trade, states), -price(replace(trade, direction=-1), states))
    assert pv01(trade, MODEL) == pytest.approx(trade.notional * 1e-4 * price_unit)
    for side in (-1, 1):
        up = replace(par, direction=side, strike=float(fair + 1e-4))
        assert clean_pv(up, MODEL) == pytest.approx(-side * pv01(up, MODEL), abs=1e-7)


def test_schedule_preserves_forward_start_and_short_final_period():
    assert_array_equal(schedule(PAYER), [0.5, 1, 1.5, 2, 2.25])
    assert_array_equal(schedule(EUR_PAYER), [0.75, 1.25, 1.75, 2.25])
    assert_array_equal(schedule(replace(PAYER, maturity=0.03)), [0.03])
    assert_array_equal(schedule(FORWARD), [1.75])
    assert len(schedule(replace(PAYER, frequency=1 / 12, maturity=5))) == 60


@pytest.mark.parametrize("trade", [PAYER, EUR_PAYER, FORWARD])
def test_equal_history_gives_equal_mark_when_every_future_innovation_changes(trade):
    # Two independent paths share all states through t. Their later rate,
    # spot and account histories are different. Include a mid-coupon date.
    t = 7
    states = simulate(MODEL, GRID, 8, 934)
    for values in (
        states.x_usd,
        states.x_eur,
        states.spot,
        states.discount,
        states.discount_eur,
    ):
        values[: t + 1, 1] = values[: t + 1, 0]
        assert np.any(values[t + 1 :, 0] != values[t + 1 :, 1])
    marks = price(trade, states)
    assert_array_equal(marks[: t + 1, 0], marks[: t + 1, 1])
    assert np.any(marks[t + 1 :, 0] != marks[t + 1 :, 1])
    # A truncated simulation has no realised DFs at future payments at all.
    short = simulate(MODEL, GRID[: t + 1], 8, 934)
    assert_allclose(price(trade, short)[-1, 0], marks[t, 0], rtol=1e-13)
    # The overnight accounts may only be read up to the observation date.
    poisoned = replace(
        states, discount=states.discount.copy(), discount_eur=states.discount_eur.copy()
    )
    poisoned.discount[t + 1 :] = poisoned.discount_eur[t + 1 :] = np.nan
    assert_array_equal(price(trade, poisoned, indices=range(t + 1)), marks[: t + 1])


@pytest.mark.parametrize("trade", [PAYER, EUR_PAYER])
def test_payment_jumps_and_accruals_compound_overnight(trade):
    states = simulate(MODEL, GRID, 16, 822)
    before = price(trade, states, before_payment=True)
    after = price(trade, states)
    before_accrual = accrued(trade, states, before_payment=True)
    after_accrual = accrued(trade, states)
    account = 1 / (states.discount if trade.currency == "USD" else states.discount_eur)
    start = trade.start
    for end in schedule(trade):
        i = int(np.searchsorted(GRID, end))
        s = int(np.searchsorted(GRID, start))
        for k in (i - 1, i):
            interest = account[k] / account[s] - 1
            net = trade.notional * (interest - trade.strike * (GRID[k] - start))
            fx = states.spot[k] if trade.currency == "EUR" else 1
            if k < i:
                assert_allclose(after_accrual[k], net * fx, atol=2e-8)
        assert_allclose(before[i] - after[i], net * fx, atol=2e-8)
        assert_allclose(before_accrual[i], net * fx, atol=2e-8)
        assert_allclose(after_accrual[i], 0)
        start = end
    assert_array_equal(after[GRID >= trade.maturity], 0)
    assert_array_equal(before[GRID > trade.maturity], 0)


def test_compounded_interest_belongs_only_to_its_unpaid_coupon():
    states = simulate(MODEL, GRID, 8, 172)
    # The final stub accrues from 2Y. At 2.125Y half of its interest is known.
    s, i = np.searchsorted(GRID, [2.0, 2.125])
    end = PAYER.maturity
    growth = states.discount[s] / states.discount[i]
    last = states.bond("USD", i, end)
    expected = PAYER.notional * (growth - last * (1 + PAYER.strike * (end - 2.0)))
    original = price(PAYER, states, indices=[i])[0]
    assert_allclose(original, expected, atol=5e-9)
    states.discount[s] *= 1.01  # more interest since the last payment
    after = price(PAYER, states, indices=[i])
    assert np.all(after[0] > original)
    states.discount[s - 4] *= 1.05  # prior, already paid coupon
    states.x_usd[: i - 1] += 0.05  # the short rate on past dates
    assert_array_equal(price(PAYER, states, indices=[i]), after)


def test_missing_accrual_start_is_never_filled_from_a_later_date():
    states = simulate(MODEL, [0.0, 0.1, 0.6, 1.0], 8, 1)
    with pytest.raises(ValueError, match="accrual start at 0.5"):
        price(PAYER, states, indices=[2])
    # Only the first accrual start at t=0 is needed to price at 0.1Y.
    assert np.isfinite(price(PAYER, states, indices=[1])).all()


def test_deterministic_discounted_cashflows_with_negative_rates_and_stub():
    model = replace(MODEL, sigma_usd=0, sigma_eur=0, fx_vol=0)
    states = simulate(model, GRID, 4, 33)
    np.testing.assert_allclose(states.discount[:, 0], model.usd.df(GRID))
    np.testing.assert_allclose(states.discount_eur[:, 0], model.eur.df(GRID))
    np.testing.assert_allclose(
        states.spot[:, 0], model.spot * model.eur.df(GRID) / model.usd.df(GRID)
    )
    for trade in (PAYER, EUR_PAYER):
        curve = model.usd if trade.currency == "USD" else model.eur
        ends = schedule(trade)
        starts = np.insert(ends[:-1], 0, trade.start)
        payments = trade.notional * (
            curve.df(starts) / curve.df(ends) - 1 - trade.strike * (ends - starts)
        )
        marks = price(trade, states)
        for i, t in enumerate(GRID):
            fx = states.spot[i, 0] if trade.currency == "EUR" else 1
            outstanding = sum(
                c * curve.df(end) / curve.df(t)
                for c, end in zip(payments, ends, strict=True)
                if end > t
            )
            assert_allclose(marks[i], fx * outstanding, atol=2e-8)


def test_fx_pre_and_post_delivery():
    states = simulate(MODEL, GRID, 20, 42)
    marks = price(FORWARD, states)
    k = np.searchsorted(GRID, FORWARD.maturity)
    delivered = FORWARD.notional * (states.spot[k] - FORWARD.strike)
    assert_allclose(
        price(FORWARD, states, indices=[k], before_payment=True)[0],
        delivered,
        atol=1e-8,
    )
    assert_array_equal(marks[k:], 0)
    assert_array_equal(accrued(FORWARD, states), 0)


@pytest.mark.parametrize("trade", [PAYER, EUR_PAYER, FORWARD])
def test_row_selection_preserves_duplicates_order_and_source_arrays(trade):
    states = simulate(MODEL, GRID, 32, 27)
    original = states.x_usd.copy(), states.x_eur.copy(), states.spot.copy()
    rows = [9, 0, 7, 9, 19, 1, 6]
    for side in (True, False):
        all_rows = price(trade, states, before_payment=side)
        assert_array_equal(price(trade, states, indices=rows, before_payment=side), all_rows[rows])
    assert price(trade, states, indices=[]).shape == (0, 32)
    assert_array_equal(original, (states.x_usd, states.x_eur, states.spot))
    for bad in ([-1], [len(GRID)], [0.5], [[1]], True):
        with pytest.raises(ValueError, match="row indices"):
            price(trade, states, indices=bad)


def test_forward_start_swap_against_quantlib():
    """Match economics exactly with a 90-day start and ten 180-day ACT/360 coupons."""
    ql = pytest.importorskip("QuantLib")
    from xva_core.curves import synthetic_market

    market = synthetic_market()
    model = Model(market.usd, market.eur, market.spot)
    deal = replace(PAYER, notional=50e6, start=0.25, maturity=5.25, strike=0.04)
    settings = ql.Settings.instance()
    saved = settings.evaluationDate
    try:
        today = ql.Date(3, ql.February, 2026)
        settings.evaluationDate = today
        dates = [today + days for days in range(90, 1891, 180)]
        calendar, day_count = ql.NullCalendar(), ql.Actual360()
        coupons = ql.Schedule(dates, calendar, ql.Unadjusted)
        discounts = [market.usd.df((date - today) / 360) for date in dates]
        curve = ql.YieldTermStructureHandle(
            ql.DiscountCurve([today, *dates], [1, *discounts], day_count)
        )
        index = ql.IborIndex(
            "Reference",
            ql.Period(180, ql.Days),
            0,
            ql.USDCurrency(),
            calendar,
            ql.Unadjusted,
            False,
            day_count,
            curve,
        )
        swap = ql.VanillaSwap(
            ql.VanillaSwap.Payer,
            deal.notional,
            coupons,
            deal.strike,
            day_count,
            coupons,
            index,
            0,
            day_count,
            ql.Unadjusted,
        )
        swap.setPricingEngine(ql.DiscountingSwapEngine(curve))
        assert clean_pv(deal, model) == pytest.approx(swap.NPV(), rel=0, abs=1e-5)
        assert par_rate(deal, model) == pytest.approx(swap.fairRate(), rel=0, abs=1e-13)
        assert pv01(deal, model) == pytest.approx(-swap.fixedLegBPS(), rel=0, abs=1e-7)
    finally:
        settings.evaluationDate = saved


def test_running_overnight_coupon_against_quantlib():
    """Season an OIS with past fixings, then reprice it on each simulated curve."""
    ql = pytest.importorskip("QuantLib")
    deal = replace(PAYER, notional=50e6, maturity=2.0)
    # A 180-day coupon is 72 days old at the observation date.
    states = simulate(MODEL, [0.0, 0.5, 0.7], 8, 515)
    marks = price(deal, states)[2]
    settings = ql.Settings.instance()
    saved = settings.evaluationDate
    start = ql.Date(3, ql.February, 2026)
    today = start + 252
    calendar, day_count = ql.NullCalendar(), ql.Actual360()
    curve = ql.RelinkableYieldTermStructureHandle()
    index = ql.OvernightIndex("Reference", 0, ql.USDCurrency(), calendar, day_count, curve)
    dates = [start + days for days in range(0, 721, 180)]
    try:
        settings.evaluationDate = today
        for path in range(8):
            growth = states.discount[1, path] / states.discount[2, path]
            fixing = 360 * (growth ** (1 / 72) - 1)
            index.clearFixings()
            index.addFixings([start + day for day in range(180, 252)], [fixing] * 72)
            future = [float(states.bond("USD", 2, t)[path]) for t in (1.0, 1.5, 2.0)]
            curve.linkTo(ql.DiscountCurve([today, *dates[2:]], [1.0, *future], day_count))
            swap = ql.OvernightIndexedSwap(
                ql.Swap.Payer,
                deal.notional,
                ql.Schedule(dates, calendar, ql.Unadjusted),
                deal.strike,
                day_count,
                index,
            )
            swap.setPricingEngine(ql.DiscountingSwapEngine(curve))
            assert marks[path] == pytest.approx(swap.NPV(), rel=0, abs=1e-5)
    finally:
        index.clearFixings()
        settings.evaluationDate = saved


def test_reject_unrepresentable_bond_or_mtm():
    states = simulate(MODEL, [0, 0.25], 8, 28)
    states.x_usd[1] = 10000
    with pytest.raises(ValueError, match="bond price"):
        states.bond("USD", 1, 3)
    states.x_usd[1] = 0
    states.spot[1, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        price(FORWARD, states)


@pytest.mark.parametrize("trade", [PAYER, EUR_PAYER, FORWARD])
def test_direct_cashflows_match_pre_and_post_payment_marks(trade):
    states = simulate(MODEL, GRID, 48, 13)
    rows = np.searchsorted(GRID, schedule(trade))
    jumps = price(trade, states, indices=rows, before_payment=True) - price(
        trade, states, indices=rows
    )
    paid = cashflows(trade, states)
    assert_allclose(paid, jumps, rtol=0, atol=2e-8)
    assert_array_equal(paid, -cashflows(replace(trade, direction=-1), states))
    with pytest.raises(ValueError, match="accrual and payment"):
        cashflows(trade, simulate(MODEL, [0.0, 0.25], 4, 82))
