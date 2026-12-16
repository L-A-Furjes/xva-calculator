"""Independent cash-flow, exposure, loss and legal-set checks."""

from dataclasses import replace
from math import exp, log, sqrt
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr, ndtri

from xva_core.curves import CreditCurve, CreditQuotes
from xva_core.domain import CSA, Agreement, Book, Credit, Settings, Trade
from xva_core.engine.collateral import initial_vm, margin_balances, replacement, variation_margin
from xva_core.engine.credit import credit_curves, model_for, weights
from xva_core.engine.grid import Grid, grid_for
from xva_core.engine.results import Adjustments, estimate
from xva_core.engine.sampling import Pool
from xva_core.engine.valuation import run_many, value
from xva_core.portfolios import PRESETS, preset
from xva_core.pricing import price, simulate


def test_signed_bridge_reconciles_every_level(base_run):
    r = base_run
    assert r.xva.cva < 0 < r.xva.dva
    assert r.xva.fva < 0 and r.xva.mva < 0 and r.xva.kva < 0
    assert r.xva.bilateral == r.xva.cva + r.xva.dva
    assert r.adjusted == pytest.approx(r.clean + sum(r.xva.items().values()))
    assert r.xva.total == pytest.approx(r.uncertainty.mean, abs=1e-8)
    assert r.cva_uncertainty.mean == pytest.approx(r.xva.cva)
    assert r.xva.cva == pytest.approx(r.gross_cva + r.netting_benefit + r.collateral_benefit)
    assert r.netting_benefit > 0 and r.collateral_benefit > 0
    assert r.ead == pytest.approx(sum(s.capital.ead for s in r.sets.values()))
    assert r.notional > 0
    for s in r.sets.values():
        np.testing.assert_allclose(s.contributions.sum(axis=1), list(s.xva.items().values()))
        assert (
            s.profile.epe[-1]
            == s.profile.ene[-1]
            == s.im[-1]
            == s.vm_held[-1]
            == s.vm_posted[-1]
            == 0
        )
    assert r.profile.peak_time == r.profile.times[np.argmax(r.profile.pfe95)]
    assert r.profile.peak > 0
    assert np.all(r.profile.ene <= 0)
    assert np.all(r.profile.epe >= 0)
    assert np.all(r.profile.pfe95 <= r.profile.pfe99)
    assert np.all(r.gross.epe >= r.unsecured.epe - 1e-7)
    assert r.profile.pfe99[-1] == 0


@pytest.mark.parametrize("name", PRESETS)
def test_all_presets(name, demo_market, fast):
    b = preset(name, demo_market)
    r = value(b, demo_market, fast)
    assert all(np.isfinite([r.adjusted, r.ead, r.profile.peak]))
    assert r.profile.times[-1] == max(t.maturity for t in b.trades)
    if name == "Daily margin":
        assert r.profile.average < r.unsecured.average
        assert r.xva.mva < 0
    if name == "Unsecured":
        np.testing.assert_array_equal(r.profile.pfe95, r.unsecured.pfe95)
        assert r.collateral_benefit == pytest.approx(0, abs=1e-7)


def test_legal_netting_and_diversification(demo_market, fast):
    net = preset("Offset & netting", demo_market)
    t, s = net.trades
    separate = replace(net, trades=(t, replace(s, netting_set="AST-02")))
    r, u = run_many((net, separate), demo_market, fast)
    assert r.clean == r.profile.peak == r.ead == r.xva.total == 0
    assert r.gross.peak > 0 and u.profile.peak > 0 and u.xva.cva < 0 < u.xva.dva
    np.testing.assert_array_equal(r.gross.pfe99, u.profile.pfe99)
    np.testing.assert_array_equal(u.names[t.counterparty].epe, u.profile.epe)
    assert u.netting_benefit == pytest.approx(0, abs=1e-8)
    assert u.profile.peak < sum(s.profile.peak for s in u.sets.values())


def test_no_cross_counterparty_netting(demo_market, fast):
    b = preset("Offset & netting", demo_market)
    cp = "Other"
    other = replace(
        b,
        trades=(b.trades[0], replace(b.trades[1], counterparty=cp, netting_set="Two")),
        agreements=(b.agreements[0], Agreement("Two", cp)),
        credits=(*b.credits, (cp, Credit())),
    )
    r = value(other, demo_market, fast)
    assert r.clean == 0 and r.profile.peak > 0
    np.testing.assert_allclose(r.profile.epe, sum(p.epe for p in r.names.values()))


def test_no_spreads_and_no_costs(cross, demo_market, fast):
    zero = CreditQuotes((1.0, 20.0), (0.0, 0.0))
    b = replace(cross, credits=tuple((name, Credit()) for name, _ in cross.credits))
    m = replace(demo_market, cpty=zero, bank=zero)
    r = value(b, m, replace(fast, funding=0, im_funding=0, hurdle=0))
    assert r.xva == Adjustments()
    assert r.clean == r.adjusted


def test_first_default_decomposition_and_zero_lgd(base_run):
    g = base_run.grid
    cp = CreditCurve((10.0,), (0.0,), 1.0, (0.03,), (0.0,))
    bank = CreditCurve((10.0,), (0.0,), 0.4, (0.04,), (0.0,))
    w = weights(g, cp, bank, base_run.settings)
    total = 1 - exp(-0.07 * g.nodes[-1])
    assert w.cp_first.sum() == pytest.approx(total * 3 / 7)
    assert w.bank_first.sum() == pytest.approx(total * 4 / 7)
    assert w.joint_time.sum() == pytest.approx(total / 0.07)
    np.testing.assert_array_equal(w.cva, 0)
    assert (w.dva > 0).all()


def test_mta_checks_change_and_remunerates_cash():
    csa = CSA(True, 10, 20, 1, 10, 0)
    marks = np.array(
        [[110.0, -110.0], [125.0, -125.0], [130.0, -130.0], [140.0, -140.0], [9.0, -9.0]]
    )
    df = np.array([[1.0, 1.0], [1.0, 1.0], [0.95, 0.95], [0.94, 0.94], [0.93, 0.93]])
    out = margin_balances(marks, df, csa)
    expected = np.array([100, 100, 100, 0.94 * 130, 0])
    np.testing.assert_allclose(out[:, 0], expected)
    np.testing.assert_allclose(out[:, 1], -expected)
    assert initial_vm(30, csa) == 20 and initial_vm(-30, csa) == -20
    assert initial_vm(29, csa) == 0 and initial_vm(500, CSA()) == 0


def test_gap_cash_and_vm_use_real_business_days(demo_market, fast):
    # A default just before a payment should not erase the unpaid cash flow.
    times = np.array([0.0, 0.004, 0.008, 0.012, 0.016, 0.02])
    grid = Grid(times, times, np.arange(len(times)))
    model = model_for(demo_market, replace(fast, sigma_usd=0, sigma_eur=0, fx_vol=0))
    states = simulate(model, times, 4, 0)
    raw = np.array([[100.0], [98.0], [95.0], [30.0], [29.0], [0.0]]) * np.ones((1, 4))
    csa = CSA(True, 0, 0, 2, 2, 0)
    vm = variation_margin(raw, states.discount, grid, csa, 0.02)
    assert vm[0, 0] == 100 and vm[1, 0] == pytest.approx(100 / states.discount[1, 0])
    assert vm[2, 0] == 95 and vm[-1, 0] == 0
    cash = {3: np.full(4, 65.0), 5: np.full(4, 28.0)}
    close = replacement(raw, states.discount, grid, csa, 0.02, cash)
    d = states.discount[:, 0]
    assert close[1, 0] == pytest.approx((30 + 65) * d[3] / d[1])
    assert close[2, 0] == pytest.approx((29 * d[4] + 65 * d[3]) / d[2])
    assert close[3, 0] == pytest.approx(28 * d[5] / d[3])
    assert close[-1, 0] == 0
    # Payments at the default time have settled. No remaining MPOR for an unsecured set.
    np.testing.assert_array_equal(replacement(raw, states.discount, grid, CSA(), 0.02, cash), raw)


def test_zero_gap_perfect_vm_on_call_grid(demo_market):
    t = Trade("test", "FX", "CP", "X", "EUR", 1e6, 0.24, 1.05, 1)
    b = Book("Test", (t,), (Agreement("X", "CP", CSA(True, mpor_days=0)),), (("CP", Credit()),))
    r = value(b, demo_market, Settings(paths=64, steps_per_year=25))
    # Zero risk exactly at settled calls, positive risk in between.
    on_call = np.isclose(r.profile.times * 250, np.round(r.profile.times * 250))
    assert np.max(r.profile.epe[on_call]) < 1e-7
    assert np.max(r.profile.epe[~on_call]) > 0
    assert r.xva.cva < 0 and r.xva.fva < 0
    assert r.sets["X"].capital.mpor_days == 10
    assert r.unsecured.peak > 0


def test_pathwise_discounting_includes_covariance(demo_market):
    book = preset("Offset & netting", demo_market)
    trade = book.trades[0]
    b = replace(book, trades=(trade,))
    s = Settings(paths=512, sigma_usd=0.026, steps_per_year=4)
    r = value(b, demo_market, s)
    g = r.grid
    states = simulate(model_for(demo_market, s), g.times, s.paths, s.seed)
    positive = price(trade, states, indices=g.rows[1::2]).clip(min=0)
    d = states.discount[g.rows[1::2]]
    w = weights(g, *credit_curves(demo_market, b.credits[0][1], s), s)
    exact = w.cva @ (d * positive).mean(axis=1)
    biased = w.cva @ (d.mean(axis=1) * positive.mean(axis=1))
    assert r.xva.cva == pytest.approx(exact, abs=1e-9)
    assert abs(exact - biased) > 100


def test_cva_against_black_exposure_under_fixed_rates(demo_market):
    # An uncollateralised EUR receivable is a call on an FX forward when clipped at zero.
    t = Trade("FX", "FX", "CP", "X", "EUR", 1e6, 2.0, demo_market.fx_forward(2.0), 1)
    b = Book("Analytic", (t,), (Agreement("X", "CP"),), (("CP", Credit()),))
    s = Settings(paths=8192, steps_per_year=12, sigma_usd=0, sigma_eur=0)
    r = value(b, demo_market, s)
    w = weights(r.grid, *credit_curves(demo_market, Credit(), s), s)
    f = demo_market.fx_forward(t.maturity)
    analytic = []
    for u in r.grid.mid:
        # Under fixed rates the ATM quotes interpolate the integrated variance.
        knots = np.array((0.0, *demo_market.fx_atm.times))
        total = np.append(0.0, knots[1:] * np.square(demo_market.fx_atm.vols))
        vol = sqrt(np.interp(u, knots, total))
        d1 = log(f / t.strike) / vol + vol / 2
        analytic.append(
            t.notional * demo_market.usd.df(t.maturity) * (f * ndtr(d1) - t.strike * ndtr(d1 - vol))
        )
    assert abs(r.xva.cva - w.cva @ analytic) < 4 * r.cva_uncertainty.se
    assert r.cva_uncertainty.pairs == 4096 and r.batches > 1


def test_deterministic_and_reproducibility(cross, demo_market, fast, base_run):
    r = value(cross, demo_market, fast)
    np.testing.assert_array_equal(r.pair_costs, base_run.pair_costs)
    assert value(cross, demo_market, replace(fast, seed=5)).xva.total != r.xva.total
    deterministic = value(cross, demo_market, replace(fast, sigma_usd=0, sigma_eur=0, fx_vol=0))
    np.testing.assert_allclose(deterministic.profile.epe, deterministic.profile.pfe95, atol=1e-7)
    assert deterministic.uncertainty.se < 1e-8


def test_pooled_estimator_matches_pair_formula():
    pair = np.array([1.0, 2.0, 3.0, 5.0, 8.0])
    e = estimate(pair)
    assert e.mean == pytest.approx(np.mean(pair))
    assert e.se == pytest.approx(np.std(pair, ddof=1) / np.sqrt(5))
    assert e.lower < e.mean < e.upper


@pytest.mark.parametrize(
    ("payoff", "quantile"),
    [(lambda z: np.maximum(z, 0), ndtri(0.95)), (np.abs, ndtri(0.975))],
    ids=["one-sided", "even"],
)
def test_pfe_interval_covers_the_true_quantile(payoff, quantile):
    """Antithetic partners of an even payoff are equal, so a pair counts for one path."""
    grid = SimpleNamespace(nodes=np.arange(41.0))
    rng = np.random.default_rng(404)
    covered = []
    for _ in range(40):
        z = rng.standard_normal((81, 512))
        paths = payoff(np.concatenate([z, -z], axis=1))
        pool = Pool(grid, paths.shape[1])
        pool.add(paths, np.zeros_like(paths))
        profile = pool.finish()
        low, high = profile.pfe95_interval
        assert (low <= profile.pfe95).all() and (profile.pfe95 <= high).all()
        covered.append((low <= quantile) & (quantile <= high))
    assert np.mean(covered) == pytest.approx(0.95, abs=0.025)


def test_event_grid_off_cycle(cross, demo_market, fast):
    trade = replace(cross.trades[0], maturity=1.37, start=0.17, frequency=0.5)
    b = replace(cross, trades=(trade,))
    g = grid_for((b,), fast, demo_market.cpty.times)
    assert {0, 0.17, 0.67, 1.17, 1.37}.issubset(g.nodes)
    with pytest.raises(ValueError, match="Missing pricing"):
        g.locate(np.array([1.23]))
    with pytest.raises(ValueError, match="at least one"):
        grid_for((replace(b, trades=()),), fast, ())


def test_sparse_pricing_matches_full_grid_when_terms_and_maturities_change(
    monkeypatch, cross, demo_market, fast
):
    """Cover both directions of the union, with a stub, nonzero MTA and multiple MPORs."""
    from xva_core.engine import valuation
    from xva_core.engine.grid import PricingRows, pricing_rows

    extended = replace(cross.trades[1], id="EXT", start=0.16, maturity=8.18)
    amended = replace(
        cross,
        trades=cross.trades + (extended,),
        agreements=tuple(
            replace(a, csa=CSA(True, 12_500, 1400, 6, 9, 500)) for a in cross.agreements
        ),
    )
    shorter = replace(
        cross,
        trades=(cross.trades[1],),
        agreements=tuple(replace(a, csa=CSA(True, 0, 0, 9, 17)) for a in cross.agreements),
    )
    books = (shorter, cross, amended)
    sparse = run_many(books, demo_market, fast)
    grid = sparse[0].grid
    plans = pricing_rows(books, grid)
    assert all(len(plan.indices) < len(grid.times) for plan in plans.values())

    def full(books, grid):
        return {
            a.name: PricingRows(np.arange(len(grid.times)), grid)
            for book in books
            for a in book.active
        }

    monkeypatch.setattr(valuation, "pricing_rows", full)
    for r, ref in zip(sparse, run_many(books, demo_market, fast), strict=True):
        assert r.run_id == ref.run_id
        for array, expected in (
            (r.pair_costs, ref.pair_costs),
            (r.profile.pfe99, ref.profile.pfe99),
            (r.profile.epe, ref.profile.epe),
            (r.profile.ene, ref.profile.ene),
        ):
            np.testing.assert_allclose(array, expected, rtol=0, atol=1e-8)
        for key, s in r.sets.items():
            np.testing.assert_allclose(s.vm_posted, ref.sets[key].vm_posted, rtol=0, atol=1e-8)
            np.testing.assert_allclose(s.vm_held, ref.sets[key].vm_held, rtol=0, atol=1e-8)


@pytest.mark.parametrize("i", [0, 2, 4, 6, 8])
def test_marginal_risk_on_original_dates(base_run, i):
    from xva_core.deal import incremental
    from xva_core.diagnostics import trade_contribution

    r = base_run
    t = r.book.trades[i]
    risk = trade_contribution(r, t.id)
    b = replace(r.book, trades=tuple(other for other in r.book.trades if other.id != t.id))
    d = incremental(b, t, r.market, r.settings)
    assert d.before.run_id == r.run_id
    assert risk.peak == pytest.approx(d.peak_change, abs=1e-7)
    assert risk.ead == pytest.approx(d.ead_change)
    assert risk.xva.total == pytest.approx(d.delta.total)
    assert risk.uncertainty.se == pytest.approx(d.uncertainty.se)
    assert risk.solo.average == pytest.approx(r.trades[t.id].average)
    np.testing.assert_allclose(risk.solo.epe, r.trades[t.id].epe)
    np.testing.assert_allclose(risk.solo.ene, r.trades[t.id].ene)
    assert risk.solo.peak > 0 and risk.solo.pfe99[-1] == 0


def test_last_trade_and_offsetting_risk(demo_market, fast):
    from xva_core.diagnostics import trade_contribution

    b = preset("Offset & netting", demo_market)
    r = value(b, demo_market, fast)
    with pytest.raises(ValueError, match="Choose"):
        trade_contribution(r, "absent")
    for t in b.trades:
        item = trade_contribution(r, t.id)
        assert item.peak < 0 and item.ead < 0
        single = value(replace(b, trades=(t,)), demo_market, fast)
        alone = trade_contribution(single, t.id)
        assert alone.xva == single.xva and alone.peak == single.profile.peak
        np.testing.assert_array_equal(alone.solo.pfe99, single.profile.pfe99)


def test_large_comparisons_replay_same_grid_in_groups(monkeypatch, cross, demo_market, fast):
    from xva_core.engine import valuation

    extra = replace(cross.trades[1], id="Ext", maturity=8.125)
    books = (cross, cross.with_trade(extra), replace(cross, trades=(extra,)))
    together = run_many(books, demo_market, fast)
    size = len(together[0].grid.nodes) * fast.paths
    monkeypatch.setattr(valuation, "_MAX_QUANTILE_VALUES", 6 * size)
    separate = run_many(books, demo_market, fast)
    for r, s in zip(together, separate, strict=True):
        assert r.run_id == s.run_id
        np.testing.assert_array_equal(r.pair_costs, s.pair_costs)
        np.testing.assert_array_equal(r.profile.pfe99, s.profile.pfe99)
    monkeypatch.setattr(valuation, "_MAX_QUANTILE_VALUES", size)
    with pytest.raises(ValueError, match="memory budget"):
        run_many(books, demo_market, fast)
