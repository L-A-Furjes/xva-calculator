"""Small analytic portfolios that expose aggregation and sampling errors."""

from dataclasses import replace
from math import expm1, sqrt

import numpy as np
import pytest
from scipy.special import ndtr, ndtri

from xva_core.curves import CreditQuotes, bootstrap_ois
from xva_core.deal import incremental, solve_quote
from xva_core.domain import CSA, Agreement, Book, Credit, Settings, Trade
from xva_core.engine.grid import call_times, grid_for
from xva_core.engine.valuation import value
from xva_core.risk import Shock, impact

FX = Trade("F", "FX", "Client", "A", "EUR", 10e6, 1, 1.2, 1)
PARAMS = Settings(
    paths=2048,
    steps_per_year=25,
    sigma_usd=0,
    sigma_eur=0,
    fx_vol=0.14,
    funding=0.01,
    capital_ratio=0,
)


def one(trade, csa=None):
    return Book(
        "Test", (trade,), (Agreement("A", "Client", csa or CSA()),), (("Client", Credit()),)
    )


@pytest.fixture
def flat(demo_market):
    # At zero rates and with full accrued premium on default, a flat running
    # spread divided by LGD is exactly the constant intensity.
    rates = bootstrap_ois([0.25, 2, 12], [0, 0, 0])
    return replace(
        demo_market,
        usd=rates,
        eur=rates,
        spot=1.2,
        cpty=CreditQuotes((2.0,), (0.018,)),
        bank=CreditQuotes((1.0,), (0.009,)),
    )


def test_separate_sets_closed_form_losses_and_cs01(flat):
    """The bank has zero net clean PV but one receivable and one liability."""
    buy = replace(FX, strike=1.1)
    sell = replace(buy, id="S", netting_set="B", direction=-1)
    book = replace(
        one(buy),
        trades=(buy, sell),
        agreements=(Agreement("A", "Client"), Agreement("B", "Client")),
    )
    result = value(book, flat, replace(PARAMS, paths=6, fx_vol=0))
    assert result.clean == 0

    def expected(cp_spread):
        intensity = (cp_spread + 0.009) / 0.60
        live_value = 1e6 * -expm1(-intensity) / intensity
        return live_value * np.array([-cp_spread, 0.009, -0.01])

    base = expected(0.018)
    actual = result.xva
    np.testing.assert_allclose([actual.cva, actual.dva, actual.fva], base, rtol=0, atol=1e-7)
    moved = impact(result, Shock("Client", "1 bp", cp_bp=1)).xva
    np.testing.assert_allclose(
        [moved.cva, moved.dva, moved.fva], expected(0.0181) - base, rtol=0, atol=1e-7
    )


def test_tiny_long_trade_does_not_extend_all_existing_capital(flat):
    """At zero rates and no defaults, per-trade linear run-off integrates exactly."""
    zero = CreditQuotes((1.0,), (0.0,))
    market = replace(flat, cpty=zero, bank=zero)
    swap = Trade("I", "IRS", "Client", "A", "USD", 100e6, 1, 0, 1)
    small = replace(swap, id="J", maturity=10, notional=0.01)
    settings = replace(PARAMS, paths=4, steps_per_year=2, capital_ratio=0.08, hurdle=0.10)
    deal = incremental(one(swap), small, market, settings)
    # Both start today, have MF = 1 and share the same supervisory factor.
    weights = [t.notional * -expm1(-0.05 * t.maturity) for t in (swap, small)]
    life = np.average([1.0, 10.0], weights=weights)
    expected = -0.08 * 0.10 * deal.after.ead * life / 2
    assert deal.after.xva.kva == pytest.approx(expected, rel=0, abs=1e-8)
    assert abs(deal.delta.kva) < 0.001


def test_short_atm_forward_retains_pre_delivery_tail_risk(flat):
    deal = replace(FX, maturity=1 / 12)
    result = value(one(deal), flat, replace(PARAMS, paths=4096, steps_per_year=12))
    t = result.profile.peak_time
    assert 0.9 * deal.maturity < t < deal.maturity
    vol = PARAMS.fx_vol * sqrt(t)
    analytic = deal.notional * flat.spot * expm1(vol * ndtri(0.95) - 0.5 * vol**2)
    assert result.profile.peak == pytest.approx(analytic, rel=0.1)
    assert result.profile.pfe99[-1] == 0


@pytest.mark.parametrize(
    "frequency, days, steps, other",
    [
        (5, 0, 25, 0),
        (5, 10, 25, 0),
        (1, 0, 1, 0),
        (1, 10, 2, 0),
        (1, 10, 12, 2),
        (10, 10, 1, 20),
    ],
)
def test_vm_gap_matches_a_forward_start_option_even_on_resonant_grids(
    flat, frequency, days, steps, other
):
    """Regular intervals or a second call calendar can make midpoints hit settled calls.

    At zero rates, the gap on a margined EUR forward is N times (S_close - S_call),
    including the unpaid delivery if close-out reaches maturity. Each positive
    or negative part has the value of an ATM forward-start FX option. Funding
    uses the current mark, so its exposure is independent of the MPOR.
    """
    csa = CSA(True, frequency_days=frequency, mpor_days=days)
    book = one(FX, csa)
    if other:
        # A second set with a zero-value swap changes only the grid.
        extra = Trade("I", "IRS", "Client", "B", "USD", 1e6, 1, 0, 1)
        mirror = Agreement("B", "Client", CSA(True, frequency_days=other, mpor_days=0))
        book = replace(book, trades=(FX, extra), agreements=(*book.agreements, mirror))
    result = value(book, flat, replace(PARAMS, steps_per_year=steps))
    rate = (0.018 + 0.009) / 0.60
    step = frequency / 250

    def option(gap):
        return flat.spot * FX.notional * (2 * ndtr(PARAMS.fx_vol * np.sqrt(gap) / 2) - 1)

    g = result.grid
    call = np.floor(g.mid / step + 1e-10) * step
    live = -np.diff(np.exp(-rate * g.nodes)) / rate
    funding = live @ option(np.maximum(0, g.mid - call))
    close = np.minimum(FX.maturity, g.mid + days / 250)
    replacement = live @ option(np.maximum(0, close - call))
    targets = [-0.018 * replacement, 0.009 * replacement, -0.01 * funding]
    actual = [result.xva.cva, result.xva.dva, result.xva.fva]
    se = result.pair_costs[:3].std(axis=1, ddof=1) / sqrt(PARAMS.paths / 2)
    assert np.all(np.abs(np.subtract(actual, targets)) <= 5 * se)
    # Bound the time integration bias separately from stochastic sampling error.
    time = (np.arange(200_000) + 0.5) / 200_000
    age, decay = time % step, np.exp(-rate * time)
    gap = np.minimum(age + days / 250, FX.maturity - time + age)
    assert funding == pytest.approx(np.mean(decay * option(age)), rel=0.02)
    assert replacement == pytest.approx(np.mean(decay * option(gap)), rel=0.015)
    assert result.profile.peak > 0


def test_observation_one_grid_tick_before_a_call_uses_previous_vm():
    csa = CSA(True, frequency_days=25, mpor_days=25)
    dates = np.array([0.0, 0.2 - 1e-11, 0.2])
    np.testing.assert_array_equal(call_times(dates, csa, 1.0), [0, 0.1, 0.2])


def test_quote_grid_ignores_redundant_standalone_view():
    book = one(FX, CSA(True))
    extra = replace(FX, id="New", maturity=0.37)
    books = (book, book.with_trade(extra))
    settings = replace(PARAMS, steps_per_year=12)
    ordinary = grid_for(books, settings, ())
    quote = grid_for((*books, one(extra, CSA(True))), settings, ())
    assert ordinary.fingerprint(settings) == quote.fingerprint(settings)


@pytest.mark.parametrize("calls", [(1, 2), (1, 5), (2, 10), (5, 20), (1, 250)])
@pytest.mark.parametrize("lag", [0, 10])
def test_integration_points_sample_every_call_cycle_evenly(calls, lag):
    """Two sets with different call dates share one grid. Neither may be sampled too early."""
    a = replace(FX, maturity=4)
    b = replace(a, id="B", netting_set="B")
    first = one(a, CSA(True, frequency_days=calls[0]))
    other = Agreement("B", "Client", CSA(True, frequency_days=calls[1], mpor_days=lag))
    book = replace(first, trades=(a, b), agreements=(*first.agreements, other))
    grid = grid_for((book,), replace(PARAMS, steps_per_year=12), ())
    assert np.all(np.diff(grid.nodes) > 1e-8)
    assert np.all((grid.nodes[:-1] < grid.mid) & (grid.mid < grid.nodes[1:]))
    weights = np.diff(grid.nodes) / 4
    for days in calls:
        phase = np.round(grid.mid * 250, 9) % days / days
        assert weights @ np.sqrt(phase) == pytest.approx(2 / 3, rel=0.02)
        # The MPOR dilutes an error in the phase, so losses tolerate a wider one.
        assert weights @ phase == pytest.approx(1 / 2, rel=0.05)


def test_solve_quote_resolves_tiny_tickets_in_pips(flat):
    # With deterministic zero rates and FX, a par ticket adds no future cash
    # flows and no exposure. Any other strike changes the bank's adjusted PV.
    base = one(replace(FX, strike=1.1))
    ticket = replace(FX, id="Ticket", notional=1, strike=1.1)
    deal = incremental(base, ticket, flat, replace(PARAMS, paths=4, fx_vol=0))
    assert 0 < deal.adjusted < 0.5
    solution = solve_quote(deal)
    assert abs(solution.quote - flat.spot) < 1e-6
    assert abs(solution.residual) <= 0.01 * deal.pv01
    for bad in [0, np.nan, np.inf]:
        with pytest.raises(ValueError, match="tolerance"):
            solve_quote(deal, tolerance=bad)


def test_inactive_counterparty_cannot_affect_credit_risk(flat):
    active = one(FX)
    extra = replace(
        active,
        agreements=(*active.agreements, Agreement("B", "Idle")),
        credits=(*active.credits, ("Idle", Credit(-1000, 0.99))),
    )
    a, b = [value(book, flat, replace(PARAMS, paths=8)) for book in (active, extra)]
    for shock in [Shock("Zero", "0"), Shock("Recovery", "+1 pp", recovery_pp=1)]:
        assert impact(a, shock).xva == impact(b, shock).xva


@pytest.mark.parametrize("duration", [1.0, 10.0, 30.0])
def test_exactly_offset_pair_does_not_move_kva(flat, duration):
    from xva_core.engine.valuation import run_many

    base = Trade("Base", "IRS", "Client", "A", "USD", 100e6, 10, 0.0, 1)
    reverse = replace(base, id="Long", notional=1e9, maturity=duration)
    hedge = replace(reverse, id="Short", direction=-1)
    b = one(base)
    settings = replace(PARAMS, paths=8, steps_per_year=4, capital_ratio=0.08)
    original, offset = run_many((b, b.with_trade(reverse).with_trade(hedge)), flat, settings)
    assert original.ead == pytest.approx(offset.ead, abs=1e-8, rel=0)
    assert original.xva.kva == pytest.approx(offset.xva.kva, abs=1e-8, rel=0)
    assert original.xva.kva < 0


def test_different_strikes_preserve_fixed_receipt_and_capital(flat):
    zero = CreditQuotes((1.0,), (0.0,))
    market = replace(flat, cpty=zero, bank=zero)
    own = replace(FX, strike=1.1, maturity=2.0)
    offset = replace(FX, id="Offset", direction=-1, maturity=2.0)
    result = value(
        one(own).with_trade(offset),
        market,
        replace(PARAMS, paths=8, capital_ratio=0.08, hurdle=0.10),
    )
    assert result.sets["A"].capital.addon == pytest.approx(0.0)
    assert result.ead == pytest.approx(1.4e6)
    assert result.xva.kva == pytest.approx(-1.4e6 * 0.08 * 0.10 * 2 / 2)


@pytest.mark.parametrize("direction", [True, 1.0, -1.0, 0])
def test_direction_contract_prevents_unprintable_reports(direction):
    with pytest.raises(ValueError, match="Direction"):
        replace(FX, direction=direction)


@pytest.mark.parametrize("steps,spot_time,lag", [(12, 0.5 / 12, 12), (24, 11.5 / 24, 10)])
@pytest.mark.parametrize("strike", [1.1, 1.3])
def test_mpor_ending_on_payment_preserves_cash_even_at_rounded_midpoint(
    flat, steps, spot_time, lag, strike
):
    """The payment completing the MPOR must be included exactly once."""
    trade = replace(FX, maturity=spot_time + lag / 250, strike=strike)
    r = value(
        one(trade, CSA(True, mpor_days=lag)),
        flat,
        replace(PARAMS, steps_per_year=steps, paths=4, fx_vol=0),
    )
    assert r.profile.average == pytest.approx(0, abs=1e-7)
    assert r.xva.cva == pytest.approx(0, abs=1e-7)
    assert r.xva.dva == pytest.approx(0, abs=1e-7)
    assert r.profile.peak == pytest.approx(0, abs=1e-7)


@pytest.mark.parametrize("product, sizes", [("IRS", (7, -4, -3)), ("FX", (10, 20, -30))])
def test_split_offset_has_no_capital_charge(demo_market, product, sizes):
    from xva_core.engine.credit import model_for
    from xva_core.pricing import par_rate

    s = Settings(paths=4)
    t = replace(
        FX, maturity=0.5, product=product, currency="EUR" if product == "FX" else "USD", strike=0.04
    )
    t = replace(t, strike=par_rate(t, model_for(demo_market, s)))
    legs = tuple(
        replace(t, id=f"T{i}", direction=-1 if size < 0 else 1, notional=abs(size) * 1e6)
        for i, size in enumerate(sizes)
    )
    r = value(replace(one(t), trades=legs), demo_market, s)
    assert r.ead == pytest.approx(0, abs=1e-7)
    assert r.xva.kva == pytest.approx(0, abs=1e-7)
    assert r.xva.total == pytest.approx(0, abs=1e-7)


@pytest.mark.parametrize("maturity,alternate", [(1.0, sum([0.1] * 10)), (5.0, 5.000000000000001)])
def test_equivalent_schedule_keys_cannot_cross_supervisory_buckets(flat, maturity, alternate):
    t = Trade("I", "IRS", "Client", "A", "USD", 100e6, maturity, 0, 1)
    reverse = replace(t, id="H", maturity=alternate, direction=-1)
    r = value(replace(one(t), trades=(t, reverse)), flat, replace(PARAMS, paths=4))
    assert {leg.bucket for leg in r.sets["A"].capital.legs} == {2}
    assert r.ead == 0


def test_equivalent_schedule_keys_do_not_change_runoff(flat):
    long = Trade("I", "IRS", "Client", "A", "USD", 100e6, 10, 0, 1)
    short = replace(FX, maturity=0.3, notional=1e9)
    s = replace(PARAMS, paths=4, steps_per_year=4, capital_ratio=0.08, fx_vol=0)

    def capital(end):
        third = replace(short, id="H", maturity=end, direction=-1)
        return value(replace(one(long), trades=(long, short, third)), flat, s).xva.kva

    assert capital(0.1 + 0.2) == pytest.approx(capital(0.3), abs=1e-8)


def test_mta_tie_under_severe_cancellation_does_not_depend_on_order(flat):
    large = tuple(replace(FX, id=f"Large{i}", notional=1e12, strike=1.5) for i in range(8))
    offsets = tuple(replace(x, id=f"Hedge{i}", direction=-1) for i, x in enumerate(large))
    small = replace(FX, notional=2_500_000.1, strike=1.1)
    csa = CSA(True, mta=250_000.01, frequency_days=25)
    for trades in (large + (small,) + offsets, (small,) + large + offsets):
        book = replace(one(small, csa), trades=trades)
        r = value(book, flat, replace(PARAMS, steps_per_year=12, paths=4, fx_vol=0))
        data = r.sets["A"]
        assert data.vm_held[0] == data.capital.vm
        np.testing.assert_allclose(data.vm_held[:-1], 250000.01, rtol=0, atol=1e-6)
        assert r.xva.cva == pytest.approx(0, abs=1e-7)
        assert r.xva.dva == pytest.approx(0, abs=1e-7)
