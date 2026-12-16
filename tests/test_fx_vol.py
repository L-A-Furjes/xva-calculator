"""Independent term-variance integrals and wiring of the FX volatility bootstrap."""

from dataclasses import replace
from math import expm1, sqrt

import numpy as np
import pytest
from scipy.integrate import quad

from xva_core.curves import ATMVols
from xva_core.domain import Settings
from xva_core.engine.credit import model_for
from xva_core.engine.valuation import value
from xva_core.portfolios import preset
from xva_core.pricing import SpotVol, bootstrap_fx_vol, fx_forward_vol
from xva_core.risk import Shock, bucket_shocks, impact, stressed_inputs
from xva_core.storage import load_scenario, scenario_json


def black_vol(model, expiry, delivery=None):
    """Integrate the instantaneous forward variance without the transition engine."""
    delivery = expiry if delivery is None else delivery

    def b(a, u):
        return u if a == 0 else -expm1(-a * u) / a

    def variance(u, level):
        d = model.sigma_usd * b(model.a_usd, delivery - u)
        e = -model.sigma_eur * b(model.a_eur, delivery - u)
        return (
            d * d
            + e * e
            + level**2
            + 2 * (d * e * model.rho_de + d * level * model.rho_dx + e * level * model.rho_ex)
        )

    total = 0.0
    start = 0.0
    for stop, level in zip(model.spot_vol.times, model.spot_vol.levels, strict=True):
        last = stop == model.spot_vol.times[-1]
        end = expiry if last else min(stop, expiry)
        if end > start:
            total += quad(variance, start, end, args=(level,), epsabs=1e-16)[0]
        start = stop
    return sqrt(total / expiry)


CURVE = SpotVol((0.1, 0.5, 1.0, 3.0, 8.0), (0.09, 0.14, 0.05, 0.2, 0.11))


@pytest.mark.parametrize("a", [0.0, 0.0001, 0.17, 1.0])
def test_recover_a_term_structure_under_stochastic_rates(demo_market, a):
    model = replace(model_for(demo_market, Settings()), a_eur=a, fx_vol=CURVE)
    quotes = [(t, black_vol(model, t)) for t in CURVE.times]
    fit = bootstrap_fx_vol(replace(model, fx_vol=0.3), reversed(quotes))
    assert fit.times == CURVE.times
    np.testing.assert_allclose(fit.levels, CURVE.levels, rtol=0, atol=1e-10)
    for expiry, delivery in [(0.03, 0.03), (0.7, 0.9), (2.0, 7.0), (8.0, 8.0), (12.0, 20.0)]:
        assert fx_forward_vol(model, expiry, delivery) == pytest.approx(
            black_vol(model, expiry, delivery), abs=1e-12
        )


def test_default_market_reprices_every_quoted_expiry(demo_market):
    atm = demo_market.fx_atm
    model = model_for(demo_market, Settings())
    assert len(atm.times) == 10 and not atm.assumed
    for t, vol in zip(atm.times, atm.vols, strict=True):
        assert fx_forward_vol(model, t) == pytest.approx(vol, abs=1e-14)
        assert black_vol(model, t) == pytest.approx(vol, abs=1e-12)
    # Both rate correlations offset part of a long option's variance here. A spot
    # volatility read directly from the ten-year quote would underprice it.
    flat = replace(model, fx_vol=atm.vols[-1])
    assert fx_forward_vol(flat, 10) < atm.vols[-1] - 0.002


def test_unattainable_variance_keeps_the_closest_level(demo_market):
    model = model_for(demo_market, Settings())
    # Total variance falls between the first two quotes.
    quotes = [(1.0, 0.20), (2.0, 0.10), (3.0, 0.20)]
    fit = bootstrap_fx_vol(model, quotes)
    solved = replace(model, fx_vol=fit)
    assert fx_forward_vol(solved, 1.0) == pytest.approx(0.20, abs=1e-14)
    assert fx_forward_vol(solved, 2.0) > 0.10
    assert fx_forward_vol(solved, 3.0) == pytest.approx(0.20, abs=1e-14)
    for change in (0.001, 0.01):
        worse = replace(fit, levels=(fit.levels[0], fit.levels[1] + change, fit.levels[2]))
        assert fx_forward_vol(replace(model, fx_vol=worse), 2.0) > fx_forward_vol(solved, 2.0)


@pytest.mark.parametrize("sigma", [1e-7, 1e-5, 0.0001, 0.4])
def test_flat_strip_without_rate_risk_is_the_spot_volatility(demo_market, sigma):
    model = model_for(demo_market, Settings(sigma_usd=0, sigma_eur=0))
    fit = bootstrap_fx_vol(model, [(t, sigma) for t in (0.5, 1.0, 7.0)])
    np.testing.assert_allclose(fit.levels, sigma, rtol=1e-9)


def test_invalid_strips_are_rejected(demo_market):
    model = model_for(demo_market, Settings())
    for bad in [[(1, 0.12), (1, 0.15)], [(1, 0.12), (2, -0.01)], [(0, 0.1)], [(1, np.nan)]]:
        with pytest.raises(ValueError):
            bootstrap_fx_vol(model, bad)
    for times, levels in [((), ()), ((1, 2), (0.1,)), ((2, 1), (0.1, 0.1)), ((1,), (-0.1,))]:
        with pytest.raises(ValueError):
            SpotVol(times, levels)
    with pytest.raises(ValueError, match="positive"):
        ATMVols((1.0,), (0.0,))


def test_flat_override_roundtrip(cross, demo_market, fast):
    s = replace(fast, fx_vol=0.12)
    b, restored = load_scenario(scenario_json(cross, s, demo_market), demo_market)
    assert (b, restored) == (cross, s)
    assert model_for(demo_market, s).spot_vol.levels == (0.12,)
    flat, curve = value(b, demo_market, s), value(b, demo_market, fast)
    assert flat.run_id == curve.run_id and flat.valuation_id != curve.valuation_id
    assert flat.clean == curve.clean and flat.profile.peak != curve.profile.peak


def test_shocks_move_quotes_and_bootstrap_again(base_run):
    """Vega is a move in ATM quotes. Other shocks leave those quotes repriced."""
    atm = base_run.market.fx_atm

    def implied(shock):
        market, settings = stressed_inputs(base_run, shock)
        model = model_for(market, settings)
        return np.array([fx_forward_vol(model, t) for t in atm.times])

    base = np.array(atm.vols)
    np.testing.assert_allclose(implied(Shock("Vega", "pp", fx_vol_pp=1)), base + 0.01, atol=1e-14)
    np.testing.assert_allclose(implied(Shock("Spike", "%", vol_pct=40)), 1.4 * base, atol=1e-14)
    for kept in ({"usd_sigma_bp": 1}, {"corr_points": 0.1}, {"usd_bp": 50}, {"spot_pct": -8}):
        np.testing.assert_allclose(implied(Shock("Other", "", **kept)), base, atol=1e-14)
    override = value(base_run.book, base_run.market, replace(base_run.settings, fx_vol=0.1))
    _, settings = stressed_inputs(override, Shock("Both", "", vol_pct=10, fx_vol_pp=1))
    assert settings.fx_vol == pytest.approx(0.12)


def test_vega_ladder_adds_up_to_the_parallel_move(demo_market, fast):
    # Minimum transfers would add small jumps between two nearby valuations. A tiny
    # bump keeps the positive-part kinks of 128 paths from blurring the sum.
    base = value(preset("Unsecured", demo_market), demo_market, fast)
    shocks = bucket_shocks(demo_market, "FX vol")
    assert [s.name for s in shocks][:3] == ["FX 1M", "FX 3M", "FX 6M"]
    small = [replace(s, fx_vol_pp=0.003) for s in shocks]
    ladder = [impact(base, s).xva.cva for s in small]
    total = impact(base, Shock("All", "pp", fx_vol_pp=0.003)).xva.cva
    assert total < 0 and sum(ladder) == pytest.approx(total, rel=0.002)
    # EUR swaps convert to USD until year seven. The ten-year quote cannot matter.
    assert shocks[-1].fx_bucket == 10 and ladder[-1] == 0 != ladder[-2]
