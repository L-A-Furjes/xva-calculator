"""Independent term-variance calculations and wiring of the FX calibration."""

from dataclasses import replace
from math import expm1, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from xva_core.domain import Settings
from xva_core.engine.credit import model_for
from xva_core.engine.valuation import value
from xva_core.pricing import fit_fx_vol, fx_forward_vol
from xva_core.risk import Shock, impact, stressed_inputs
from xva_core.storage import load_scenario, scenario_json


def forward_variance(model, t):
    """Integrate instantaneous forward risk, independent of the transition engine."""

    def b(a, u):
        return u if a == 0 else -expm1(-a * u) / a

    def variance(u):
        d = model.sigma_usd * b(model.a_usd, u)
        e = -model.sigma_eur * b(model.a_eur, u)
        s = model.fx_vol
        return (
            d * d
            + e * e
            + s * s
            + 2 * (d * e * model.rho_de + d * s * model.rho_dx + e * s * model.rho_ex)
        )

    return quad(variance, 0, t)[0] / t


@pytest.mark.parametrize("a", [0.0, 0.0001, 0.17, 1.0])
def test_recover_flat_diffusion_under_stochastic_rates(demo_market, a):
    model = replace(model_for(demo_market, Settings()), a_eur=a, fx_vol=0.135)
    quotes = [(t, sqrt(forward_variance(model, t))) for t in (1 / 365, 0.25, 1, 2, 6, 10, 30)]
    fit = fit_fx_vol(replace(model, fx_vol=0.3), quotes)
    assert fit.sigma == pytest.approx(model.fx_vol, abs=1e-12)
    assert fit.rmse_bp < 1e-8
    for t, q in quotes:
        assert fx_forward_vol(model, t) == pytest.approx(q, abs=1e-12)


def test_variance_fit_matches_separate_minimisation(demo_market):
    m = model_for(demo_market, Settings())
    quotes = [(q.time, q.observed) for q in demo_market.fx_vols]
    fit = fit_fx_vol(m, quotes)

    def loss(x):
        return sum((forward_variance(replace(m, fx_vol=x), t) - v * v) ** 2 for t, v in quotes)

    ref = minimize_scalar(loss, method="bounded", bounds=(0, 1), options={"xatol": 1e-13})
    assert ref.success
    assert fit.sigma == pytest.approx(ref.x, abs=1e-8)
    assert loss(fit.sigma) < loss(m.fx_vol)
    residuals = [
        1e4 * (sqrt(forward_variance(replace(m, fx_vol=fit.sigma), t)) - v) for t, v in quotes
    ]
    np.testing.assert_allclose(fit.residuals_bp, residuals, atol=1e-8)
    assert fit.rmse_bp == pytest.approx(np.sqrt(np.mean(np.square(residuals))))


def test_unidentifiable_strip_and_boundary_are_rejected(demo_market):
    m = model_for(demo_market, Settings())
    for bad in [[], [(1, 0.12)], [(1, 0.12), (1, 0.15)], [(1, 0.12), (2, -0.01)]]:
        with pytest.raises(ValueError):
            fit_fx_vol(m, bad)
    with pytest.raises(ValueError, match="boundary"):
        fit_fx_vol(replace(m, sigma_usd=0, sigma_eur=0), [(1, 1), (3, 1)])

    # Construct two tenors with the same negative linear coefficient.
    # A synthetic strip then admits two distinct, positive, exact solutions.
    def mean_b(t):
        return (1 + expm1(-0.6 * t) / (0.6 * t)) / 0.6

    foreign = 0.01 * 2.5 / (mean_b(10) - mean_b(5))
    ambiguous = replace(
        m,
        a_usd=0,
        a_eur=0.6,
        sigma_usd=0.01,
        sigma_eur=foreign,
        rho_dx=0.5,
        rho_ex=0.5,
        fx_vol=0.02,
    )
    quotes = [(t, sqrt(forward_variance(ambiguous, t))) for t in (5, 10)]
    with pytest.raises(ValueError, match="unique"):
        fit_fx_vol(ambiguous, quotes)


def test_fitted_state_roundtrip_and_shocks(cross, demo_market, fast):
    with pytest.raises(ValueError, match="manual"):
        replace(fast, fit_fx=True, fx_vol=0.12)
    with pytest.raises(ValueError, match="manual"):
        replace(fast, fit_fx="yes")
    s = replace(fast, fit_fx=True)
    b, restored = load_scenario(scenario_json(cross, s, demo_market), demo_market)
    assert (b, restored) == (cross, s)
    r = value(b, demo_market, s)
    base = value(b, demo_market, fast)
    assert r.run_id == base.run_id and r.valuation_id != base.valuation_id
    assert r.clean == base.clean and r.profile.peak != base.profile.peak
    assert impact(r, Shock("Zero", "0")).adjusted == 0
    sigma = model_for(demo_market, s).fx_vol
    for shock, step in [
        (Shock("Rates", "bp", usd_sigma_bp=1), 0),
        (Shock("Vol", "pp", fx_vol_pp=1), 0.01),
    ]:
        m, params = stressed_inputs(r, shock)
        assert not params.fit_fx
        assert model_for(m, params).fx_vol == pytest.approx(sigma + step)


@pytest.mark.parametrize("sigma", [1e-7, 1e-6, 1e-5, 0.0001])
def test_unique_small_positive_fit_is_identifiable(demo_market, sigma):
    model = model_for(demo_market, Settings(sigma_usd=0, sigma_eur=0))
    assert fit_fx_vol(model, [(1.0, sigma), (2.0, sigma)]).sigma == pytest.approx(sigma, abs=1e-14)
