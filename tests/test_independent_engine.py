"""Rebuild collateral and discounted losses from individual simulated cash flows."""

from dataclasses import replace
from math import exp, expm1

import numpy as np
import pytest
from numpy.testing import assert_allclose

from xva_core.curves import CreditQuotes, bootstrap_cds, bootstrap_ois
from xva_core.deal import incremental, solve_quote
from xva_core.diagnostics import wrong_way
from xva_core.domain import CSA, Agreement, Book, Credit, Settings, Trade
from xva_core.engine.credit import model_for
from xva_core.engine.valuation import value
from xva_core.pricing import simulate
from xva_core.risk import Shock, impact


@pytest.fixture
def zero_rates(demo_market):
    zero = bootstrap_ois([0.25, 2], [0, 0])
    return replace(
        demo_market,
        usd=zero,
        eur=zero,
        spot=1.2,
        cpty=CreditQuotes((1.0,), (0.018,)),
        bank=CreditQuotes((1.0,), (0.009,)),
    )


def test_incremental_ticket_crosses_the_positive_part_and_reprices_to_par(zero_rates):
    """The new short cancels an asset. Its standalone value includes a DVA benefit."""
    long = Trade("Long", "FX", "Client", "A", "EUR", 1e6, 1, 1.1, 1)
    sell = replace(long, id="Short", notional=2e6, strike=1.15, direction=-1)
    book = Book("Test", (long,), (Agreement("A", "Client"),), (("Client", Credit()),))
    settings = Settings(paths=4, sigma_usd=0, sigma_eur=0, fx_vol=0, funding=0.01, hurdle=0)
    deal = incremental(book, sell, zero_rates, settings)
    duration = -expm1(-0.045) / 0.045
    expected = 100_000 * duration * (0.018 + 0.01)
    assert deal.after.adjusted == pytest.approx(0, abs=1e-8)
    assert deal.standalone.xva.total == pytest.approx(100_000 * duration * 0.009)
    assert deal.delta.total == pytest.approx(expected)
    assert deal.netting_benefit == pytest.approx(100_000 * duration * 0.018)
    assert deal.quote == pytest.approx(1.2 - expected / sell.notional)
    # At the adjusted strike, the marginal cost changes. In this deterministic
    # example the repriced break-even quote must return to the flat spot.
    solved = solve_quote(deal)
    assert solved.quote == pytest.approx(1.2, rel=0, abs=1e-10)
    at_par = incremental(book, replace(sell, strike=zero_rates.spot), zero_rates, settings)
    assert solve_quote(at_par).iterations == 0


def test_joint_credit_and_funding_shock_reconciles_to_full_revaluation(cross, demo_market):
    """Rebuild the quotes, recovery assumptions and pricing inputs independently."""
    settings = Settings(paths=32)
    base = value(cross, demo_market, settings)
    shock = Shock(
        "Mixed", "bp and pp", cp_bp=31, bank_bp=-4, recovery_pp=3, funding_bp=12, im_bp=-3
    )
    expected_book = replace(
        cross,
        credits=tuple((name, replace(c, recovery=c.recovery + 0.03)) for name, c in cross.credits),
    )
    inputs = replace(
        demo_market,
        cpty=demo_market.cpty.bumped(0.0031),
        bank=demo_market.bank.bumped(-0.0004),
    )
    terms = replace(
        settings, funding=settings.funding + 0.0012, im_funding=settings.im_funding - 0.0003
    )
    full = value(expected_book, inputs, terms)
    delta = impact(base, shock)
    assert delta.run_id == base.run_id == full.run_id
    assert delta.clean == delta.ead == delta.peak == 0
    assert_allclose(
        list(delta.xva.items().values()),
        list((full.xva - base.xva).items().values()),
        rtol=0,
        atol=1e-7,
    )


@pytest.mark.parametrize("direction", [-1, 1])
def test_stale_vm_after_partial_settlement_survives_until_next_call(zero_rates, direction):
    """A deterministic EUR delivery removes the mark before its VM is returned."""
    trade = Trade("First", "FX", "Client", "A", "EUR", 10e6, 0.502, 1.1, direction)
    remaining = replace(trade, id="Last", maturity=1, strike=zero_rates.spot)
    agreement = Agreement("A", "Client", CSA(True, frequency_days=5, mpor_days=10))
    book = Book("Test", (trade, remaining), (agreement,), (("Client", Credit()),))
    settings = Settings(
        paths=4, steps_per_year=12, sigma_usd=0, sigma_eur=0, fx_vol=0, funding=0.01, hurdle=0
    )
    result = value(book, zero_rates, settings)
    # At zero rates, the flat hazard is the running spread divided by LGD.
    # The joint survival integral extends from payment until the next weekly call.
    joint = (0.018 + 0.009) / 0.6
    balance = 1e6 * (exp(-joint * trade.maturity) - exp(-joint * 0.52)) / joint
    expected = [-0.018, 0, -0.01] if direction == -1 else [0, 0.009, 0]
    actual = [result.xva.cva, result.xva.dva, result.xva.fva]
    assert_allclose(actual, np.multiply(balance, expected), rtol=0, atol=1e-8)


@pytest.mark.parametrize(
    "spot, strike, notional, settles",
    [
        (1.2, 1.1, 1e6, True),
        (1.3, 1.2, 1e6, True),
        (1.2, 1.199, 1e8, True),
        (1.2, 1.199999, 1e11, True),
        (1.2, 1.10000001, 1e6, False),
    ],
)
def test_mta_equality_is_independent_of_binary_representation(
    zero_rates, spot, strike, notional, settles
):
    """An exact MTA settles. A payment one cent short remains outstanding."""
    trade = Trade("F", "FX", "Client", "A", "EUR", notional, 1, strike, 1)
    agreement = Agreement("A", "Client", CSA(True, mta=100_000))
    book = Book("Test", (trade,), (agreement,), (("Client", Credit()),))
    settings = Settings(paths=4, sigma_usd=0, sigma_eur=0, fx_vol=0)
    result = value(book, replace(zero_rates, spot=spot), settings)
    item = result.sets["A"]
    expected = notional * (spot - strike) if settles else 0
    assert_allclose(item.capital.vm, expected, rtol=0, atol=1e-8)
    assert_allclose(item.vm_held[:-1], expected, rtol=0, atol=1e-8)
    if expected:
        assert abs(result.xva.cva) < 1e-8
    else:
        assert result.xva.cva < -1_000


@pytest.mark.parametrize("threshold", [0.0, 100_000.01])
def test_wrong_way_driver_does_not_standardise_roundoff_or_future_loss(demo_market, threshold):
    # All left boundaries coincide with settled calls. With every path deep
    # in the money, the current net residual is exactly the threshold, while
    # the subsequent post-default exposure remains stochastic.
    trade = Trade("F", "FX", "Client", "A", "EUR", 1e11, 1, 0.5, 1)
    agreement = Agreement("A", "Client", CSA(True, threshold=threshold))
    book = Book("Test", (trade,), (agreement,), (("Client", Credit()),))
    result = value(book, demo_market, Settings(paths=256, steps_per_year=250))
    assert result.xva.cva < 0
    assert result.profile.ee_se.max() > 0
    stressed = wrong_way(result, beta=0.6)
    assert stressed.stressed == pytest.approx(stressed.base, rel=1e-12)


@pytest.mark.parametrize("beta", [-0.8, 0.8])
def test_wrong_way_loss_against_bisection_and_time_quadrature(zero_rates, beta):
    """Rebuild pathwise default probabilities for an unsecured FX forward."""
    trade = Trade("F", "FX", "Client", "A", "EUR", 1e7, 1, zero_rates.spot, 1)
    book = Book("Test", (trade,), (Agreement("A", "Client"),), (("Client", Credit()),))
    settings = Settings(paths=512, steps_per_year=6, sigma_usd=0, sigma_eur=0, fx_vol=0.15)
    result = value(book, zero_rates, settings)
    grid = result.grid
    states = simulate(model_for(zero_rates, settings), grid.times, settings.paths, settings.seed)
    asset = trade.notional * np.maximum(states.spot[grid.rows] - trade.strike, 0)
    x, w = np.polynomial.legendre.leggauss(16)
    alive = np.ones(settings.paths)
    expected = 0.0
    for k, dt in enumerate(np.diff(grid.nodes)):
        current = asset[2 * k]
        shape = np.ones_like(current)
        if current.std() > 0:
            shape = np.exp(beta * np.clip((current - current.mean()) / current.std(), -3, 3))
        # Solve for an annualised hazard preserving the client's 3% marginal.
        low, high = 0.0, 100.0
        for _ in range(64):
            level = (low + high) / 2
            survival = alive * np.exp(-level * shape * dt)
            if survival.mean() > exp(-0.03 * grid.nodes[k + 1]):
                low = level
            else:
                high = level
        # Integrate the client default density against the bank's 1.5% survival.
        hazard = level * shape
        time = dt * (1 + x[:, None]) / 2
        density = alive * hazard * np.exp(-time * hazard - 0.015 * (grid.nodes[k] + time))
        mass = dt / 2 * (w @ density)
        expected -= 0.6 * (asset[2 * k + 1] * mass).mean()
        alive = survival
    assert wrong_way(result, beta).stressed == pytest.approx(expected, rel=0, abs=1e-7)


def test_extreme_rate_assumptions_cannot_return_infinite_sampling_error(demo_market):
    """Finite simulated prices can still overflow when squared for a variance."""
    trade = Trade("F", "FX", "Client", "A", "EUR", 1e7, 50, demo_market.fx_forward(50), 1)
    book = Book("Test", (trade,), (Agreement("A", "Client"),), (("Client", Credit()),))
    settings = Settings(paths=64, steps_per_year=4, a_usd=0.0001, sigma_usd=0.14)
    with pytest.raises(ValueError, match="numerical limits|numeric range"):
        value(book, demo_market, settings)


def _ledger(states, swap, fx):
    """A two-coupon EUR payer with a short stub and a short EUR/USD forward.

    Rebuild each compounded coupon from the simulated euro money-market account.
    """
    times, spot = states.times, states.spot
    marks, payments = np.zeros_like(spot), np.zeros_like(spot)
    fix = int(np.searchsorted(times, 0.5))
    delivery = int(np.searchsorted(times, fx.maturity))
    rolled = 1 / states.discount_eur
    payments[fix] = swap.notional * (rolled[fix] - 1 - swap.strike * 0.5) * spot[fix]
    payments[-1] = swap.notional * (rolled[-1] / rolled[fix] - 1 - swap.strike * 0.25) * spot[-1]
    payments[delivery] = fx.notional * (fx.strike - spot[delivery])
    for k in range(len(times) - 1):
        terminal = states.bond("EUR", k, 0.75)
        # The interest compounded to date, less the remaining fixed leg.
        if k < fix:
            fixed = swap.strike * (0.5 * states.bond("EUR", k, 0.5) + 0.25 * terminal)
            swap_mark = rolled[k] - terminal - fixed
        else:
            swap_mark = rolled[k] / rolled[fix] - (1 + swap.strike * 0.25) * terminal
        marks[k] = swap.notional * spot[k] * swap_mark
        if k < delivery:
            receive = fx.strike * states.bond("USD", k, fx.maturity)
            pay = spot[k] * states.bond("EUR", k, fx.maturity)
            marks[k] += fx.notional * (receive - pay)
    return marks, payments


def _collateral(states, marks, terms):
    """Replay the signed balance in actual USD, accruing interest at each step."""
    balances = np.zeros_like(marks)
    calls = set(range(0, 188, terms.frequency_days))
    for k, time in enumerate(states.times[:-1]):
        if k:
            balances[k] = balances[k - 1] * states.discount[k - 1] / states.discount[k]
        if round(250 * time, 9) in calls:
            due = marks[k] - np.clip(marks[k], -terms.threshold, terms.threshold)
            transfer = np.abs(due - balances[k]) >= terms.mta
            balances[k, transfer] = due[transfer]
    return balances


def _default_weights(market, credit, settings, nodes):
    """Numerically integrate joint survival between the actual hazard knots."""
    quotes = market.cpty
    spreads = np.add(credit.spread_bp * 1e-4, quotes.spreads)
    client = bootstrap_cds(quotes.times, spreads, credit.recovery, market.usd)
    bank = bootstrap_cds(market.bank.times, market.bank.spreads, settings.bank_recovery, market.usd)
    x, w = np.polynomial.legendre.leggauss(6)
    dt = np.diff(nodes)
    points = nodes[:-1, None] + dt[:, None] * (1 + x) / 2
    live = (client.survival(points) * bank.survival(points)) @ w * dt / 2
    cp_first = -np.diff(np.log(client.survival(nodes))) * live / dt
    bank_first = -np.diff(np.log(bank.survival(nodes))) * live / dt
    return live, cp_first, bank_first


def test_mixed_currency_ledger_reconciles_every_exposure_and_adjustment(demo_market):
    """Audit the valuation engine independently of its pricer, margin and loss helpers."""
    market = replace(
        demo_market,
        cpty=CreditQuotes((0.3, 0.75), (0.010, 0.014)),
        bank=CreditQuotes((0.19, 0.55, 0.85), (0.009, 0.011, 0.012)),
    )
    swap = Trade("I", "IRS", "Client", "A", "EUR", 30e6, 0.75, 0.021, 1)
    fx = Trade("F", "FX", "Client", "A", "EUR", 20e6, 0.37, 1.12, -1)
    csa = CSA(True, threshold=100_000, mta=250_000, frequency_days=13, mpor_days=34, im=25_000)
    credit = Credit(23, 0.35)
    book = Book("Test", (swap, fx), (Agreement("A", "Client", csa),), (("Client", credit),))
    settings = Settings(paths=64, bank_recovery=0.31)
    result = value(book, market, settings)
    g = result.grid
    states = simulate(model_for(market, settings), g.times, settings.paths, settings.seed)
    marks, payments = _ledger(states, swap, fx)
    assert_allclose(result.clean, marks[0], rtol=0, atol=1e-7)
    vm = _collateral(states, marks, csa)
    account = result.sets["A"]
    held = vm[g.rows[::2]]
    assert_allclose(account.vm_held, np.maximum(held, 0).mean(axis=1), atol=1e-7)
    assert_allclose(account.vm_posted, np.maximum(-held, 0).mean(axis=1), atol=1e-7)

    # Accumulate all intervening coupons and deliveries at the money-market rate.
    discount = states.discount
    settled = np.cumsum(payments * discount, axis=0)
    close_times = np.minimum(np.round(g.evaluations + 34 / 250, 11), 0.75)
    close = np.searchsorted(g.times, close_times)
    dirty = marks[close] * discount[close] + settled[close] - settled[g.rows]
    gap = dirty / discount[g.rows] - vm[g.rows]
    positive = np.maximum(gap - csa.im, 0)
    negative = np.maximum(-gap - csa.im, 0)
    assert_allclose(result.profile.epe, positive[::2].mean(axis=1), atol=1e-7)
    assert_allclose(result.profile.ene, -negative[::2].mean(axis=1), atol=1e-7)
    assert_allclose(result.profile.pfe99, np.quantile(positive[::2], 0.99, axis=1), atol=1e-7)
    left_paths, right_paths = np.split(positive[::2], 2, axis=1)
    paired = (left_paths + right_paths) / 2
    expected_se = paired.std(axis=1, ddof=1) / np.sqrt(paired.shape[1])
    assert_allclose(result.profile.ee_se, expected_se, rtol=0, atol=1e-7)

    live, p_client, p_bank = _default_weights(market, credit, settings, g.nodes)
    rows = g.rows[1::2]
    d = discount[rows]
    cva = -(1 - credit.recovery) * (p_client @ (positive[1::2] * d))
    dva = (1 - settings.bank_recovery) * (p_bank @ (negative[1::2] * d))
    fva = -settings.funding * (live @ (np.maximum(marks[rows] - vm[rows], 0) * d))
    deterministic = market.usd.df(g.mid) * live
    mva = -csa.im * settings.im_funding * deterministic.sum()
    # Both legs have the same FX conversion and margined maturity factor.
    ir_weight = swap.notional * 0.005 * -expm1(-0.05 * swap.maturity) / 0.05
    fx_weight = fx.notional * 0.04
    ir_life = 1 - g.mid / swap.maturity
    fx_life = np.maximum(1 - g.mid / fx.maturity, 0)
    life = (ir_weight * ir_life + fx_weight * fx_life) / (ir_weight + fx_weight)
    kva = -result.ead * settings.hurdle * settings.capital_ratio * (deterministic @ life)
    expected = [cva.mean(), dva.mean(), fva.mean(), mva, kva]
    assert_allclose(list(result.xva.items().values()), expected, rtol=0, atol=1e-7)
    total = cva + dva + fva + mva + kva
    left, right = np.split(total, 2)
    assert_allclose(result.pair_costs.sum(axis=0), (left + right) / 2, rtol=0, atol=1e-7)
