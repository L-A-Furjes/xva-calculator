"""Check actual economic deltas, units, paired risk and independent estimators."""

from dataclasses import replace

import numpy as np
import pytest

from xva_core.deal import incremental, solve_quote
from xva_core.diagnostics import convergence, wrong_way
from xva_core.domain import Agreement, Credit, Settings
from xva_core.engine.credit import model_for
from xva_core.engine.results import Adjustments
from xva_core.engine.valuation import value
from xva_core.portfolios import candidate, preset
from xva_core.pricing import clean_pv
from xva_core.risk import (
    GREEKS,
    STRESSES,
    Shock,
    bucket_shocks,
    impact,
    sensitivities,
    stress_suite,
    stressed_inputs,
)


@pytest.mark.parametrize("irs,direction", [(True, -1), (True, 1), (False, -1), (False, 1)])
def test_quote_sign_and_verified_solve(cross, demo_market, fast, irs, direction):
    base = candidate(cross, demo_market, fast) if irs else replace(cross.trades[5], id="Ticket")
    ticket = replace(base, direction=direction)
    deal = incremental(cross, ticket, demo_market, fast)
    model = model_for(demo_market, fast)

    def clean(strike):
        return clean_pv(replace(ticket, strike=strike), model)

    assert clean(deal.fair) == pytest.approx(0, abs=1e-8)
    assert deal.pv01 == pytest.approx(
        -direction * (clean(ticket.strike + 1e-4) - deal.clean), abs=1e-7
    )
    assert clean(deal.quote) + deal.delta.total == pytest.approx(0, abs=1e-7)
    assert deal.unit == ("bp" if irs else "pips")
    assert deal.adjusted == pytest.approx(deal.after.adjusted - deal.before.adjusted)
    assert deal.benefit == pytest.approx(deal.delta.total - deal.standalone.xva.total)
    solution = solve_quote(deal, tolerance=0.1)
    rerun = incremental(cross, replace(ticket, strike=solution.quote), demo_market, fast)
    assert abs(rerun.adjusted) <= 0.1
    assert rerun.adjusted == pytest.approx(solution.residual, abs=1e-7)


def test_new_independent_set_has_no_sharing_benefit(cross, demo_market, fast):
    t = replace(candidate(cross, demo_market, fast), netting_set="NEW")
    b = cross.with_terms(Agreement("NEW", t.counterparty), Credit())
    d = incremental(b, t, demo_market, fast)
    assert d.benefit == pytest.approx(0, abs=1e-7)
    assert d.netting_benefit == pytest.approx(0, abs=1e-7)
    assert d.ead_change == pytest.approx(d.standalone.ead)


def test_default_offset_payer_has_positive_increment(cross, demo_market):
    s = Settings()
    b = value(cross, demo_market, s)
    d = incremental(cross, candidate(cross, demo_market, s), demo_market, s)
    assert d.before.run_id == d.after.run_id == d.standalone.run_id == b.run_id
    assert d.before.xva == b.xva
    assert d.standalone.xva.total < 0 < d.delta.total
    assert d.peak_change < 0 and d.ead_change < 0 and d.netting_benefit > 0
    assert d.uncertainty.mean == pytest.approx(d.delta.total)
    assert d.uncertainty.lower > 0
    with pytest.raises(ValueError, match="verified"):
        solve_quote(d, max_iterations=0)


def test_extended_horizon_and_grid_sharing(cross, demo_market, fast):
    t = replace(candidate(cross, demo_market, fast), maturity=8.15, frequency=0.25)
    d = incremental(cross, t, demo_market, fast)
    assert d.before.run_id == d.after.run_id == d.standalone.run_id
    assert d.before.profile.times[-1] == 8.15
    assert d.before.profile.epe[-2] == 0
    assert d.after.profile.pfe99[-1] == 0
    with pytest.raises(ValueError, match="original"):
        impact(d.before, GREEKS[0])


def test_zero_shock_and_paired_paths(base_run):
    zero = impact(base_run, Shock("No change", "0"))
    assert zero.xva == Adjustments()
    assert zero.ead == zero.peak == zero.adjusted == 0
    assert zero.run_id == base_run.run_id
    m, s = stressed_inputs(base_run, Shock("Reset", "0"))
    r = value(base_run.book, m, s)
    np.testing.assert_array_equal(r.pair_costs, base_run.pair_costs)


def test_hazard_refit_versus_rerun(base_run):
    shock = Shock("Wider", "1 bp", cp_bp=1)
    changed = impact(base_run, shock)
    m, s = stressed_inputs(base_run, shock)
    brute = value(base_run.book, m, s)
    assert changed.xva == brute.xva - base_run.xva
    assert changed.xva.cva < 0
    assert changed.clean == changed.ead == changed.peak == 0
    np.testing.assert_allclose(np.array(m.cpty.spreads) - base_run.market.cpty.spreads, 0.0001)


def test_bump_size_stability_and_units(base_run):
    # Quote rebootstrap, same paths. Avoid a discontinuous MTA boundary in this test.
    b = value(preset("Unsecured", base_run.market), base_run.market, base_run.settings)
    for attr in ("usd_bp", "eur_bp", "cp_bp", "bank_bp", "funding_bp"):
        amounts = [
            impact(b, Shock("Bump", "bp", **{attr: x})).adjusted / x for x in (0.5, 1.0, 2.0)
        ]
        np.testing.assert_allclose(amounts, amounts[1], rtol=0.01, atol=0.1)
    vols = np.array(base_run.market.fx_atm.vols)
    absolute = stressed_inputs(base_run, Shock("Absolute", "point", fx_vol_pp=1))[0]
    relative = stressed_inputs(base_run, Shock("Relative", "percent", vol_pct=1))[0]
    np.testing.assert_allclose(absolute.fx_atm.vols, vols + 0.01)
    np.testing.assert_allclose(relative.fx_atm.vols, vols * 1.01)


def test_suite_and_progress(base_run):
    log = []
    shocks = stress_suite(base_run, lambda *row: log.append(row))
    assert len(shocks) == len(STRESSES)
    assert log[-1] == (len(shocks), len(shocks), "Complete")
    assert all(x.run_id == base_run.run_id for x in shocks)
    greeks = sensitivities(base_run)
    assert len(greeks) == len(GREEKS)
    assert all(np.isfinite(x.adjusted) for x in greeks)
    assert greeks[3].xva.dva > 0 and greeks[4].clean != 0
    assert greeks[5].clean == 0
    assert greeks[8].xva.fva < 0
    assert greeks[9].xva.mva < 0


def test_key_rates_are_repriced(base_run):
    for ladder, credit in [("USD OIS", False), ("Client CDS", True)]:
        shocks = bucket_shocks(base_run.market, ladder)
        shock = next(s for s in shocks if s.cp_bucket == 5.0 or s.usd_bucket == 5.0)
        x = impact(base_run, shock)
        assert abs(x.xva.cva) > 0
        assert (x.clean == 0) == credit
    with pytest.raises(ValueError, match="pillar"):
        impact(base_run, Shock("Unknown", "1bp", cp_bp=1, cp_bucket=111))


def test_wwr_preserves_marginals_and_convergence(base_run):
    independent = wrong_way(base_run, 0)
    wrong = wrong_way(base_run, 0.55)
    right = wrong_way(base_run, -0.55)
    assert independent.stressed == pytest.approx(base_run.xva.cva, abs=1e-7)
    assert wrong.stressed < independent.stressed < right.stressed
    assert max(x.max_survival_error for x in [wrong, independent, right]) < 2e-12
    assert set(wrong.by_name) == set(base_run.names)
    levels = convergence(base_run)
    assert levels[-1] == base_run.uncertainty
    assert all(a.pairs < b.pairs for a, b in zip(levels[:-1], levels[1:], strict=True))


@pytest.mark.parametrize("bank", [False, True])
def test_foreign_rates_and_bank_credit_pillars(base_run, bank):
    r = base_run
    shocks = bucket_shocks(r.market, "Bank CDS" if bank else "EUR OIS")
    shock = next(s for s in shocks if s.eur_bucket == 5 or s.bank_bucket == 5)
    moved, _ = stressed_inputs(r, shock)
    original = r.market.bank.spreads if bank else r.market.eur.rates
    bumped = moved.bank.spreads if bank else moved.eur.rates
    change = np.array(bumped) - np.array(original)
    assert np.count_nonzero(change) == 1 and change.sum() == pytest.approx(1e-4)
    d = impact(r, shock)
    assert d.run_id == r.run_id and d.xva.dva != 0
    assert (d.clean == 0) == bank
    assert "5Y" in shock.name
    with pytest.raises(ValueError, match="quoted strips"):
        bucket_shocks(r.market, "EUR CDS")


@pytest.mark.parametrize("rates", [0.0, 45.0])
def test_single_name_deterioration_matches_explicit_repricing(base_run, rates):
    r = base_run
    cp = "Aster Metals"
    shock = Shock(
        "Customer shock",
        "CDS +50 bp, recovery −5 pp",
        cp_bp=50,
        recovery_pp=-5,
        client_name=cp,
        usd_bp=rates,
    )
    risk = impact(r, shock)
    m, s = stressed_inputs(r, Shock("Curve", "bp", usd_bp=rates))
    terms = tuple(
        (
            name,
            replace(c, spread_bp=c.spread_bp + 50, recovery=c.recovery - 0.05) if name == cp else c,
        )
        for name, c in r.book.credits
    )
    reference = value(replace(r.book, credits=terms), m, s)
    assert risk.adjusted == pytest.approx(reference.adjusted - r.adjusted, abs=1e-7)
    assert risk.xva.cva == pytest.approx(reference.xva.cva - r.xva.cva, abs=1e-7)
    if not rates:
        for key in ("LIN-01", "COB-01"):
            assert reference.sets[key].xva == r.sets[key].xva
    with pytest.raises(ValueError, match="live"):
        impact(r, replace(shock, client_name="Unused"))
    with pytest.raises(ValueError, match="parallel"):
        impact(r, replace(shock, cp_bucket=5))
