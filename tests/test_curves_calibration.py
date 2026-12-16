"""Curve regression tests, independent integration and optional QuantLib comparisons."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from xva_core.curves import (
    CreditQuotes,
    FitPoint,
    OISCurve,
    bootstrap_cds,
    bootstrap_ois,
    fit_hw,
    hw_normal_vol,
    synthetic_market,
)


@pytest.mark.parametrize("rate", [-0.015, 0.0, 0.037])
def test_ois_recovers_flat_curve_across_stubs_and_gaps(rate: float) -> None:
    # Construct every par coupon directly from the analytic discount function.
    times = (1 / 12, 0.5, 1, 1.5, 3, 5, 12.25)
    quotes = []
    for end in times:
        whole = int(end)
        annuity = sum(math.exp(-rate * i) for i in range(1, whole + 1))
        annuity += (end - whole) * math.exp(-rate * end)
        quotes.append(-math.expm1(-rate * end) / annuity)
    curve = bootstrap_ois(times, quotes)
    grid = np.linspace(0, 25, 300).reshape(10, -1)
    np.testing.assert_allclose(curve.df(grid), np.exp(-rate * grid), rtol=2e-12)
    np.testing.assert_allclose(curve.zero(grid), rate, atol=1e-13)
    np.testing.assert_allclose(curve.forward(grid, grid + 0.25), rate, atol=1e-13)
    np.testing.assert_allclose(curve.fitted, quotes, atol=1e-13)
    assert curve.zero(0.0) == pytest.approx(rate, abs=1e-13)
    assert curve.forward(0.0, 3.0) == pytest.approx(rate, abs=1e-13)
    assert curve.df(0.0) == 1.0
    assert curve.df(7.5) == pytest.approx(math.exp(-rate * 7.5), abs=1e-12)


def test_log_linear_discount_and_quote_bumps() -> None:
    market = synthetic_market()
    base = market.usd
    expected = math.sqrt(base.df(5.0) * base.df(6.0))
    assert base.df(5.5) == pytest.approx(expected)
    assert base.bumped(0) == base
    delta = np.zeros(len(base.times))
    delta[base.times.index(5.0)] = 1e-4
    bumped = base.bumped(delta)
    assert bumped.df(4.0) == base.df(4.0)
    assert bumped.df(5.0) < base.df(5.0)
    np.testing.assert_allclose(np.subtract(bumped.fitted, base.fitted), delta, atol=2e-13)
    shocked = replace(market, usd=bumped)
    assert shocked.fx_forward(5.0) > market.fx_forward(5.0)
    assert shocked.fx_forward(1.0) == market.fx_forward(1.0)
    assert market.fx_forward(0.0) == market.spot
    assert market.fx_atm.bumped(0.01, 2).vols == pytest.approx(
        [2 * v + 0.01 for v in market.fx_atm.vols]
    )
    assert all(v.fitted == market.fx_forward(v.time) for v in market.fx_forwards)


def test_rate_integrity_checks() -> None:
    curve = synthetic_market().eur
    invalid: list[tuple[list[float], list[float]]] = [
        ([], []),
        ([1], []),
        ([1, 1], [0, 0]),
        ([1, 0], [1, 2]),
        ([0], [0]),
        ([2], [np.nan]),
        ([1], [7.0]),
        ([1, 2], [0.02, 2.0]),
    ]
    for times, rates in invalid:
        with pytest.raises(ValueError):
            bootstrap_ois(times, rates)
    with pytest.raises(ValueError):
        curve.bumped([0.0])
    with pytest.raises(ValueError):
        curve.forward(2, 1)
    with pytest.raises(ValueError):
        curve.df(-1)
    with pytest.raises(ValueError):
        curve.df(np.array([1.0, np.inf]))
    with pytest.raises(ValueError):
        curve.par(0)
    with pytest.raises(ValueError):
        OISCurve((1.0,), (0.03,), (-1.0,))


@pytest.mark.parametrize("rate", [-0.017, 0.0, 0.046])
def test_cds_with_analytic_flat_spreads_including_accrued_premium(rate: float) -> None:
    # A single 1Y deposit yields exactly this constant continuous forward.
    h, recovery, quarter = 0.017, 0.40, 0.25
    g = rate + h
    df = math.exp(-g * quarter)
    a0 = (1 - df) / g if g else quarter
    a1 = (1 - (1 + g * quarter) * df) / g**2 if g else quarter**2 / 2
    fair = (1 - recovery) * h * a0 / (quarter * df + h * a1)
    discount = bootstrap_ois([1], [math.expm1(rate)])
    curve = bootstrap_cds([0.25, 1, 3, 7], [fair] * 4, recovery, discount)
    grid = np.array([0, 0.01, 0.47, 1.9, 6, 8, 11])
    np.testing.assert_allclose(curve.hazards, h, atol=2e-13)
    np.testing.assert_allclose(curve.survival(grid), np.exp(-h * grid), atol=3e-13)
    assert np.all(np.diff(curve.survival(grid)) < 0)
    assert curve.survival(0.0) == 1.0
    assert curve.survival(10.0) == pytest.approx(math.exp(-h * 10), abs=2e-12)


def test_cds_non_aligned_curve_nodes_match_continuous_quadrature() -> None:
    discount = bootstrap_ois([0.2, 1, 1.8, 3.2], [0.021, 0.022, 0.023, 0.024])
    times = [0.4, 1.1, 2.6]
    hazards = [0.008, 0.012, 0.023]

    def risky_df(t: float) -> float:
        integral = 0.008 * min(t, 0.4) + 0.012 * max(min(t, 1.1) - 0.4, 0) + 0.023 * max(t - 1.1, 0)
        return discount.df(t) * math.exp(-integral)

    def loss_density(t: float) -> float:
        return risky_df(t) * (0.008 if t <= 0.4 else 0.012 if t <= 1.1 else 0.023)

    def fair(end: float) -> float:
        nodes = [d for d in [*times, *discount.times] if d < end]
        protection = quad(loss_density, 0.0, end, points=nodes)[0]
        premium = 0.0
        for start in np.arange(0, end, 0.25):
            finish = min(start + 0.25, end)
            premium += (finish - start) * risky_df(finish)
            premium += quad(
                lambda x, a=start: (x - a) * loss_density(x), start, finish, points=nodes
            )[0]
        return 0.6 * protection / premium

    quotes = [fair(t) for t in times]
    curve = bootstrap_cds(times, quotes, 0.4, discount)
    np.testing.assert_allclose(curve.hazards, hazards, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(curve.fitted, quotes, atol=1e-12, rtol=0.0)


def test_credit_bump_is_a_quote_change_followed_by_recalibration() -> None:
    m = synthetic_market()
    q = m.cpty
    base = bootstrap_cds(q.times, q.spreads, 0.4, m.usd)
    moved = q.bumped(1.0e-4)
    wider = bootstrap_cds(moved.times, moved.spreads, 0.4, m.usd)
    np.testing.assert_allclose(np.subtract(wider.fitted, base.fitted), 1.0e-4, atol=1e-12)
    assert wider.survival(5.0) < base.survival(5.0)
    assert not np.allclose(np.subtract(wider.hazards, base.hazards), 1e-4)
    assert base.bumped(0) == q


def test_credit_limits_and_inconsistent_term_structures() -> None:
    discount = synthetic_market().usd
    for recovery in (0.0, 1.0):
        riskless = bootstrap_cds([1, 2], [0, 0], recovery, discount)
        assert riskless.survival(3.0) == 1.0
    with pytest.raises(ValueError, match="Negative"):
        CreditQuotes((1.0,), (-0.1,))
    with pytest.raises(ValueError, match="non-negative"):
        bootstrap_cds([1], [-1], 0.4, discount)
    with pytest.raises(ValueError, match="Recovery"):
        bootstrap_cds([1], [0.01], 1, discount)
    with pytest.raises(ValueError, match="No feasible"):
        bootstrap_cds([1, 2], [0.1, 0.001], 0.4, discount)
    with pytest.raises(ValueError, match="Invalid hazard"):
        replace(riskless, hazards=(0.0, -0.5))


@pytest.mark.parametrize("rate", [-0.004, 0.035])
@pytest.mark.parametrize("a", [0.0, 0.09])
def test_swaption_matches_direct_forward_measure_quadrature(rate: float, a: float) -> None:
    curve = bootstrap_ois([1], [math.expm1(rate)])
    e, vol = 1.5, 0.009
    times = np.array([1, 2, 3, 4, 4.5])
    accrual = np.array([1, 1, 1, 1, 0.5])
    forwards = np.exp(-times * rate)
    annuity = float(accrual @ forwards)
    strike = (1 - forwards[-1]) / annuity
    variance = vol**2 * ((1 - math.exp(-2 * a * e)) / (2 * a) if a else e)
    b = (1 - np.exp(-a * times)) / a if a else times

    def payoff(z: float) -> float:
        bonds = forwards * np.exp(-b * math.sqrt(variance) * z - 0.5 * b**2 * variance)
        intrinsic = max(1 - bonds[-1] - strike * (accrual @ bonds), 0.0)
        return float(math.exp(-0.5 * z**2) * intrinsic)

    expected = quad(payoff, -12, 12, epsabs=1e-13, epsrel=1e-12, points=[-0.1, 0.0])[0]
    normal = hw_normal_vol(curve, e, 4.5, a, vol)
    assert normal == pytest.approx(expected / (annuity * math.sqrt(e)), abs=1e-12)
    assert hw_normal_vol(curve, e, 4.5, a, 0) == 0


def test_calibration_recovers_known_parameters_and_retains_missing_quotes() -> None:
    curve = synthetic_market().usd
    points = [
        FitPoint(e, t, hw_normal_vol(curve, e, t, 0.12, 0.008))
        for e in (1, 3, 5)
        for t in (2, 4, 10)
    ]
    points.append(FitPoint(5, 7, None))
    result = fit_hw(curve, points, "USD", "SOFR")
    assert result.calibrated and result.rmse_bp is not None
    assert result.rmse_bp < 1e-8
    assert result.a == pytest.approx(0.12, abs=1e-9)
    assert result.sigma == pytest.approx(0.008, abs=1e-10)
    assert sum(p.residual_bp is None for p in result.points) == 1
    assert not fit_hw(curve, points[:3], "USD", "SOFR").calibrated
    assert not fit_hw(curve, points, "EUR", "EUR IBOR").calibrated
    short_curve = bootstrap_ois([1], [0.02])
    assert not fit_hw(short_curve, points, "USD", "SOFR").calibrated
    for invalid in [FitPoint(5.0, 1.0, -0.02), FitPoint(1.0, 2.0, 0.9)]:
        with pytest.raises(ValueError):
            fit_hw(curve, [invalid], "USD", "SOFR")
    with pytest.raises(ValueError):
        fit_hw(curve, points, "GBP", "SONIA")
    with pytest.raises(ValueError):
        hw_normal_vol(curve, -1.0, 1, 0.01, 0.01)
    with pytest.raises(ValueError):
        hw_normal_vol(curve, 1.0, 1, -0.01, 0.01)


def test_synthetic_surface_calibration_diagnostics() -> None:
    m = synthetic_market()
    assert m.source == "Synthetic Demo"
    assert not m.private and not m.warnings and m.available == len(m.quotes)
    for result in (m.usd_hw, m.eur_hw):
        assert result.status == "Synthetic fit"
        assert result.rmse_bp is not None and 0.1 < result.rmse_bp < 5
        errors = np.array([p.residual_bp for p in result.points])
        assert result.rmse_bp == pytest.approx(np.sqrt(np.mean(errors**2)))


def test_quantlib_jamshidian_benchmark() -> None:
    """Optional independent implementation with matching idealized schedules."""
    ql = pytest.importorskip("QuantLib")
    curve = bootstrap_ois([1, 2, 4, 8, 15], [0.032, 0.033, 0.036, 0.038, 0.045])
    ref = ql.Date(15, 1, 2025)
    previous = ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate = ref
        dc = ql.Thirty360(ql.Thirty360.BondBasis)
        cal = ql.NullCalendar()
        dates = [ref] + [ref + ql.Period(int(y), ql.Years) for y in curve.times]
        ts = ql.YieldTermStructureHandle(ql.DiscountCurve(dates, [1.0, *curve.dfs], dc))
        annual = ql.Period(1, ql.Years)
        index = ql.IborIndex(
            "Synthetic", annual, 0, ql.USDCurrency(), cal, ql.Unadjusted, False, dc, ts
        )
        engine = ql.JamshidianSwaptionEngine(ql.HullWhite(ts, 0.08, 0.011))
        for expiry, term in [(1, 1), (3, 7), (4, 10)]:
            start = ref + ql.Period(expiry, ql.Years)
            end = start + ql.Period(term, ql.Years)
            schedule = ql.Schedule(
                start,
                end,
                annual,
                cal,
                ql.Unadjusted,
                ql.Unadjusted,
                ql.DateGeneration.Forward,
                False,
            )
            annuity = sum(curve.df(expiry + i) for i in range(1, term + 1))
            strike = (curve.df(expiry) - curve.df(expiry + term)) / annuity
            irs = ql.VanillaSwap(
                ql.VanillaSwap.Payer, 1.0, schedule, strike, dc, schedule, index, 0.0, dc
            )
            swaption = ql.Swaption(irs, ql.EuropeanExercise(start))
            swaption.setPricingEngine(engine)
            benchmark = swaption.NPV() * math.sqrt(2 * math.pi / expiry) / annuity
            model = hw_normal_vol(curve, expiry, term, 0.08, 0.011)
            assert model == pytest.approx(benchmark, abs=2e-9)
    finally:
        ql.Settings.instance().evaluationDate = previous


def test_previous_calibration_diagnostics_cannot_leak_across_bases() -> None:
    market = synthetic_market()
    points = market.eur_hw.points
    result = fit_hw(market.eur, points, "EUR", "EUR IBOR")
    assert not result.calibrated and all(p.fitted is None for p in result.points)
    assert all(p.residual_bp is None for p in result.points)
    with pytest.raises(ValueError, match="Duplicate"):
        fit_hw(market.eur, [points[0], points[0]], "EUR", "€STR")
    with pytest.raises(ValueError, match="positive"):
        fit_hw(market.eur, [FitPoint(-1.0, 0.5, None)], "EUR", "€STR")


def test_equivalent_month_sums_do_not_identify_a_surface() -> None:
    c = bootstrap_ois([1.0], [0.03])
    quotes = [FitPoint(i / 12, (7 - i) / 12, 0.01) for i in range(1, 7)]
    fit = fit_hw(c, quotes, "USD", "SOFR")
    assert not fit.calibrated and "distinct" in fit.reason


def test_long_zero_coupon_swaption_is_a_single_bond_put() -> None:
    from scipy.special import ndtr

    c = bootstrap_ois([50.0], [0.0])
    a, sigma = 0.001, 0.02

    def vol(expiry: float, tenor: float) -> float:
        loading = (
            sigma
            * (-math.expm1(-a * tenor) / a)
            * math.sqrt(-math.expm1(-2 * a * expiry) / (2 * a))
        )
        return float((2 * ndtr(loading / 2) - 1) * math.sqrt(2 * math.pi / expiry) / tenor)

    assert hw_normal_vol(c, 20.0, 30.0, a, sigma) == pytest.approx(vol(20, 30), rel=1e-11)
    quotes = [
        FitPoint(e, t, vol(e, t))
        for e, t in [(3, 4), (5, 30), (10, 20), (20, 30), (15, 30), (2, 5)]
    ]
    fit = fit_hw(c, quotes, "USD", "SOFR")
    assert fit.calibrated and fit.rmse_bp is not None and fit.rmse_bp < 0.001


def test_signed_cash_threshold_in_extreme_regime() -> None:
    from xva_core.curves.swaptions import _threshold

    weights = np.array([-0.021, -0.021, 1.042])
    loading = np.array([0.25, 0.43, 4.7])
    z = _threshold(weights, loading)
    assert weights @ np.exp(-loading * z - 0.5 * loading**2) == pytest.approx(1.0, abs=1e-12)
