"""Numerical tests for exact transitions, measure changes and exposure benchmarks."""

from dataclasses import dataclass, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad
from scipy.special import ndtr

from xva_core.domain import Settings, Trade
from xva_core.engine.credit import model_for
from xva_core.pricing import (
    Model,
    SpotVol,
    clean_pv,
    fx_forward_vol,
    par_rate,
    price,
    simulate,
)
from xva_core.pricing.gaussian import _transition


@dataclass(frozen=True)
class Flat:
    rate: float

    def df(self, t):
        return np.exp(-self.rate * np.asarray(t))


MODEL = Model(
    Flat(0.036),
    Flat(0.018),
    1.12,
    a_usd=0.075,
    a_eur=0.19,
    sigma_usd=0.014,
    sigma_eur=0.021,
    fx_vol=0.17,
    rho_de=0.31,
    rho_dx=-0.26,
    rho_ex=0.63,
)
GRID = [0.0, 0.02, 0.55, 1.7, 2.0, 4.25, 7.0]
# Both volatility changes fall strictly inside a simulation step.
TERM = replace(MODEL, fx_vol=SpotVol((1.0, 3.0, 9.0), (0.08, 0.25, 0.13)))


def duration(a, t):
    return -np.expm1(-a * t) / a if a else t


def check_paired_estimate(values, expected):
    """Assess sampling error from independent *pairs*, even for nonlinear payoffs."""
    sample = values.reshape(2, -1).mean(axis=0)
    se = sample.std(ddof=1) / np.sqrt(sample.size)
    print(f"Reference {expected:.8f}   MC {sample.mean():.8f}   Paired SE {se:.8f}")
    assert abs(sample.mean() - expected) <= 5 * se + 1e-11


@pytest.mark.parametrize(
    ("h", "a", "b"),
    [(1e-10, 0.07, 0.3), (0.25, 0.0, 0.2), (2.0, 0.05, 0.18), (12.0, 1.4, 0.03), (50.0, 4.0, 4.0)],
)
def test_transition_against_integrated_brownian_kernels(h, a, b):
    # Independent quadrature catches errors in mixed endpoint/integral terms,
    # including the bridge-dependent part lost by a left-point FX discretisation.
    t, cov, root = _transition(h, a, b, MODEL.rho_de, MODEL.rho_dx, MODEL.rho_ex)
    assert_allclose(np.diag(t), [np.exp(-a * h), 1, np.exp(-b * h), 1, 1], rtol=2e-13)
    assert_allclose([t[1, 0], t[3, 2]], [duration(a, h), duration(b, h)], rtol=2e-13)
    kernels = [
        lambda s: np.exp(-a * s),
        lambda s: duration(a, s),
        lambda s: np.exp(-b * s),
        lambda s: duration(b, s),
        lambda s: 1,
    ]
    drivers = [0, 0, 1, 1, 2]
    oracle = np.empty_like(cov)
    for i, f in enumerate(kernels):
        for j, g in enumerate(kernels):
            cross = quad(lambda s, f=f, g=g: f(s) * g(s), 0, h, epsabs=1e-45, epsrel=1e-12)[0]
            oracle[i, j] = cross * MODEL.correlation[drivers[i], drivers[j]]
    assert_allclose(cov, oracle, atol=0, rtol=3e-13)
    assert_allclose(root @ root.T, oracle, atol=0, rtol=3e-13)


def test_seed_antithetics_and_unchanged_draws_after_bumps():
    s = simulate(MODEL, GRID, 128, 1729)
    repeat = simulate(MODEL, GRID, 128, 1729)
    bumped = simulate(replace(MODEL, sigma_usd=2 * MODEL.sigma_usd), GRID, 128, 1729)
    changed = simulate(MODEL, GRID, 128, 1728)
    for key in ("discount", "discount_eur", "x_usd", "x_eur", "spot"):
        assert_array_equal(getattr(s, key), getattr(repeat, key))
        assert not np.array_equal(getattr(s, key), getattr(changed, key))
    assert_array_equal(s.x_usd[:, :64], -s.x_usd[:, 64:])
    assert_array_equal(bumped.x_usd, 2 * s.x_usd)
    assert_array_equal(bumped.x_eur, s.x_eur)
    assert np.all(s.discount > 0)
    assert np.all(s.spot > 0)
    assert s.spot.shape == (len(GRID), 128)
    expected_drift = (
        -MODEL.rho_ex * MODEL.sigma_eur * MODEL.fx_vol * duration(MODEL.a_eur, np.array(GRID))
    )
    assert_allclose(s.x_eur.mean(axis=1), expected_drift, atol=1e-15)


@pytest.mark.parametrize("model", [MODEL, TERM])
def test_discounted_bond_and_converted_euro_martingales(model):
    # A material EUR/FX correlation makes a missing quanto drift detectable.
    s = simulate(model, GRID, 32768, 987)
    for k in (3, 5, 6):
        t = s.times[k]
        d = s.discount[k]
        check_paired_estimate(d, MODEL.usd.df(t))
        check_paired_estimate(d * s.spot[k], MODEL.spot * MODEL.eur.df(t))
        # One euro rolled overnight is a traded asset once converted to USD.
        check_paired_estimate(d * s.spot[k] / s.discount_eur[k], MODEL.spot)
        check_paired_estimate(d * s.bond("USD", k, 11), MODEL.usd.df(11))
        check_paired_estimate(d * s.spot[k] * s.bond("EUR", k, 11), MODEL.spot * MODEL.eur.df(11))


@pytest.mark.parametrize("model", [MODEL, TERM])
def test_discounted_positive_fx_exposure_matches_black_option_price(model):
    """The positive part of the future FX mark is an option on the T-forward."""
    trade = Trade("FX", "FX", "A", "B", "EUR", 1e6, 7, 1.22, 1)
    s = simulate(model, GRID, 32768, 767)
    end = trade.maturity

    def forward_variance(u):
        load = np.array(
            [
                model.sigma_usd * duration(model.a_usd, end - u),
                -model.sigma_eur * duration(model.a_eur, end - u),
                float(model.spot_vol.at(u)),
            ]
        )
        return load @ model.correlation @ load

    forward = par_rate(trade, model)
    for k in (3, 5, 6):
        parts = [quad(forward_variance, a, b)[0] for a, b, _ in model.spot_vol.steps(s.times[k])]
        vol = np.sqrt(sum(parts))
        assert fx_forward_vol(model, s.times[k], end) == pytest.approx(
            vol / np.sqrt(s.times[k]), abs=1e-12
        )
        d1 = np.log(forward / trade.strike) / vol + 0.5 * vol
        black = model.usd.df(end) * (forward * ndtr(d1) - trade.strike * ndtr(d1 - vol))
        before = price(trade, s, indices=[k], before_payment=True)[0]
        check_paired_estimate(s.discount[k] * np.maximum(before, 0), trade.notional * black)


@pytest.mark.parametrize("ccy", ["USD", "EUR"])
def test_discounted_swap_cashflows_and_intermediate_marks_recover_inception_pv(ccy):
    trade = Trade("Swap", "IRS", "A", "B", ccy, 20e6, 3.8, 0.031, 1, 0.5, 0.25)
    times = np.append(np.arange(0, 3.8, 0.125), 3.8)
    s = simulate(MODEL, times, 16384, 356)
    post = price(trade, s)
    coupons = price(trade, s, before_payment=True) - post
    cum_income = (s.discount * coupons).cumsum(axis=0)
    values = cum_income + s.discount * post
    for i in (1, 8, 11, len(times) - 1):
        check_paired_estimate(values[i], clean_pv(trade, MODEL))


def test_one_period_swaption_matches_analytic_bond_put():
    # EUR payoff: max(1 - (1+K) P(2,3), 0). The bank sees USD spot at exercise.
    trade = Trade("Payer", "IRS", "A", "B", "EUR", 10e6, 3, 0.018, 1, 1, 2)
    s = simulate(MODEL, [0, 2], 32768, 232)
    p, q = MODEL.eur.df(2), MODEL.eur.df(3)
    v = MODEL.sigma_eur * duration(MODEL.a_eur, 1) * np.sqrt(duration(2 * MODEL.a_eur, 2))
    forward = (1 + trade.strike) * q / p
    d1 = np.log(forward) / v + 0.5 * v
    put = p * (ndtr(v - d1) - forward * ndtr(-d1))
    value = np.maximum(price(trade, s)[1], 0)
    check_paired_estimate(s.discount[1] * value, MODEL.spot * trade.notional * put)


def test_conditional_bonds_against_quantlib():
    ql = pytest.importorskip("QuantLib")
    today = ql.Date(5, ql.March, 2026)
    s = simulate(MODEL, GRID, 8, 581)
    for ccy, factor in (("USD", s.x_usd), ("EUR", s.x_eur)):
        curve, a, sigma = MODEL.rates(ccy)
        handle = ql.YieldTermStructureHandle(
            ql.FlatForward(today, curve.rate, ql.Actual365Fixed(), ql.Continuous)
        )
        benchmark = ql.HullWhite(handle, a, sigma)
        for k, t in enumerate(s.times):
            r = curve.rate + factor[k] + 0.5 * (sigma * duration(a, t)) ** 2
            prices = [benchmark.discountBond(float(t), 8.83, float(x)) for x in r]
            assert_allclose(s.bond(ccy, k, 8.83), prices, rtol=2e-11)
            assert_array_equal(s.bond(ccy, k, t), 1)


@pytest.mark.parametrize(
    "bad",
    [
        {"spot": 0},
        {"sigma_usd": -0.1},
        {"fx_vol": np.nan},
        {"rho_dx": 1.1},
        {"rho_de": 0.95, "rho_dx": -0.95, "rho_ex": 0.95},
    ],
)
def test_invalid_inputs_are_rejected(bad):
    with pytest.raises(ValueError):
        replace(MODEL, **bad)


def test_zero_mean_reversion_and_perfect_correlation_boundaries():
    degenerate = replace(
        MODEL, a_usd=0, a_eur=0, rho_de=-1, rho_dx=1, rho_ex=-1, fx_vol=0, sigma_eur=MODEL.sigma_usd
    )
    s = simulate(degenerate, GRID, 128, 55)
    assert_array_equal(s.x_usd, -s.x_eur)
    assert_allclose(s.bond("EUR", 0, 3.4), MODEL.eur.df(3.4))
    assert np.isfinite(s.spot).all()


@pytest.mark.parametrize("times", [[1, 2], [], [0, 0], [0, 2, 1], [0, np.nan], [[0, 1]]])
def test_bad_event_times(times):
    with pytest.raises(ValueError, match="times"):
        simulate(MODEL, times, 4, 0)


def test_bad_paths_dates_and_initial_curves():
    with pytest.raises(ValueError, match="even"):
        simulate(MODEL, GRID, 5, 34)
    with pytest.raises(ValueError, match="seed"):
        simulate(MODEL, GRID, 8, -1)
    s = simulate(MODEL, GRID, 8, 34)
    for args in (
        ("JPY", 1, 2),
        ("USD", 1, 0),
        ("EUR", -1, 7),
        ("USD", True, 2),
        ("EUR", 0, np.nan),
    ):
        with pytest.raises(ValueError):
            s.bond(*args)

    class Bad:
        def df(self, t):
            return 0.9

    with pytest.raises(ValueError, match="start at one"):
        replace(MODEL, usd=Bad())
    with pytest.raises(ValueError, match="positive finite DF"):
        replace(MODEL, usd=Flat(np.nan))


def test_foreign_exchange_volatility_limits_and_domain():
    deterministic = replace(MODEL, sigma_usd=0.0, sigma_eur=0.0)
    assert fx_forward_vol(deterministic, 3.8) == pytest.approx(MODEL.fx_vol, abs=1e-15)
    assert fx_forward_vol(deterministic, 3.8, 4.0) == pytest.approx(MODEL.fx_vol, abs=1e-15)
    # Identical domestic and foreign factors cancel exactly in forward volatility.
    common = replace(
        MODEL, a_usd=0.0, a_eur=0.0, rho_de=1.0, rho_dx=0, rho_ex=0, sigma_usd=MODEL.sigma_eur
    )
    assert fx_forward_vol(common, 1.0, 12.0) == pytest.approx(MODEL.fx_vol, abs=1e-15)
    for expiry, delivery in [(0, 1), (3, 2), (np.nan, 2)]:
        with pytest.raises(ValueError):
            fx_forward_vol(MODEL, expiry, delivery)


def test_common_draws_survive_correlation_bumps_and_singular_limit():
    base = simulate(MODEL, GRID, 128, 1729)
    fx_only = simulate(replace(MODEL, rho_dx=-0.16), GRID, 128, 1729)
    assert_allclose(base.x_usd, fx_only.x_usd, atol=1e-15, rtol=0)
    assert_allclose(base.x_eur, fx_only.x_eur, atol=1e-15, rtol=0)
    assert not np.array_equal(base.spot, fx_only.spot)
    at_limit = simulate(replace(MODEL, rho_de=1.0, rho_dx=0.6, rho_ex=0.6), GRID, 128, 1729)
    assert_allclose(base.x_usd, at_limit.x_usd, atol=1e-15, rtol=0)
    with pytest.raises(ValueError, match="positive semidefinite"):
        replace(MODEL, rho_de=1.0, rho_dx=0.6, rho_ex=0.600000001)


@pytest.mark.parametrize("angle", [0.0, 1e-6, 0.03, np.pi])
def test_transition_at_rank_two_brownian_correlation(angle):
    de, dx, ex = np.cos([angle, 0.8, angle - 0.8])
    _, cov, root = _transition(1 / 250, 0.1, 0.11, de, dx, ex)
    assert_allclose(root @ root.T, cov, atol=0, rtol=2e-13)


def test_volatility_knots_between_dates_do_not_change_flat_paths():
    """A split volatility step must not bias states, whatever the grid spacing."""
    split = replace(MODEL, fx_vol=SpotVol((0.3, 1.0, 2.0), (MODEL.fx_vol,) * 3))
    fine = np.unique(np.append(GRID, [0.3, 1.0]))
    a, b = simulate(split, GRID, 64, 91), simulate(MODEL, fine, 64, 91)
    rows = np.searchsorted(fine, GRID)
    for key in ("discount", "discount_eur", "x_usd", "x_eur", "spot"):
        assert_allclose(getattr(a, key), getattr(b, key)[rows], rtol=1e-13, atol=1e-16)


def test_unreasonable_volatility_fails_instead_of_returning_zero_discounts():
    explosive = replace(MODEL, a_usd=0, sigma_usd=4)
    with pytest.raises(ValueError, match="numeric range"):
        simulate(explosive, [0, 50], 4, 42)


@pytest.mark.parametrize("ccy", ["USD", "EUR"])
def test_discounted_atm_exposure_reconciles_to_swaption_fit(ccy):
    """The analytics used for calibration and the path pricer must agree."""
    from xva_core.curves import hw_normal_vol, synthetic_market

    model = model_for(synthetic_market(), Settings())
    expiry, tenor = 2.0, 5
    payer = Trade("Swap", "IRS", "A", "B", ccy, 1e6, expiry + tenor, 0.0, 1, 1.0, expiry)
    payer = replace(payer, strike=par_rate(payer, model))
    curve, a, sigma = model.rates(ccy)
    vol = hw_normal_vol(curve, expiry, tenor, a, sigma)
    annuity = curve.df(expiry + np.arange(1, tenor + 1)).sum()
    bachelier = payer.usd_notional(model.spot) * annuity * vol * np.sqrt(expiry / (2 * np.pi))
    s = simulate(model, [0, 0.5, expiry], 32768, 224)
    positive = np.maximum(price(payer, s, indices=[2])[0], 0)
    check_paired_estimate(positive * s.discount[2], bachelier)
