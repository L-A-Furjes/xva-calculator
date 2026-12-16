"""Descriptive historical estimates use common dates and coherent units."""

from __future__ import annotations

import math

import numpy as np
import pytest

from xva_core.curves import (
    HistoricalEstimate,
    historical_estimate,
    historical_template,
    read_table,
    synthetic_market,
)

_DAYS = ("2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09")
_USD = (4.1, 4.12, 4.09, 4.1, 4.2, 4.22)
_EUR = (2.12, 2.19, 2.08, 2.09, 2.11, 2.08)
_FX = (1.19, 1.17, 1.2, 1.22, 1.18, 1.17)


def _series(values: tuple[float, ...], days: tuple[str, ...] = _DAYS) -> bytes:
    return (
        "date,rate\n" + "".join(f"{d},{v}\n" for d, v in zip(days, values, strict=True))
    ).encode()


def _check_vol_and_correlation(estimate: HistoricalEstimate, covariance: np.ndarray) -> None:
    sigma = np.sqrt(np.diag(covariance))
    rho = covariance / np.outer(sigma, sigma)
    np.testing.assert_allclose([estimate.sigma_usd, estimate.sigma_eur, estimate.fx_vol], sigma)
    np.testing.assert_allclose(
        [estimate.rho_de, estimate.rho_dx, estimate.rho_ex], [rho[0, 1], rho[0, 2], rho[1, 2]]
    )


def test_estimation_matches_sample_covariance_and_keeps_market_unchanged() -> None:
    public = synthetic_market()
    estimate = historical_estimate(_series(_USD), _series(_EUR), _series(_FX))
    increments = np.diff(np.array([_USD, _EUR, np.log(_FX)]))
    increments[:2] /= 100
    _check_vol_and_correlation(estimate, 250 * np.cov(increments))
    assert estimate.observations == 6 and estimate.changes == 5
    assert estimate.start == _DAYS[0] and estimate.end == _DAYS[-1]
    assert len(estimate.warnings) == 1
    assert "250" in estimate.warnings[0]
    assert synthetic_market() == public

    decimal = historical_estimate(
        _series(tuple(v / 100 for v in _USD)),
        _series(tuple(v / 100 for v in _EUR)),
        _series(_FX),
        rate_percent=False,
    )
    _check_vol_and_correlation(decimal, 250 * np.cov(increments))


def test_estimate_uses_intersection_and_weekday_variance_clock() -> None:
    # Missing Tuesday. Friday through Monday counts as a single interval.
    usd = _series(_USD) + b"2025-01-05,4.0\n"
    eur = _series(_EUR) + b"2025-01-05,2.1\n"
    fx = _series(_FX).replace(b"2025-01-07,1.22\n", b"") + b"2025-01-05,1.1\n"
    result = historical_estimate(usd, eur, fx)
    assert result.observations == 5
    assert len(result.warnings) == 4
    aligned = np.array([_USD, _EUR, np.log(_FX)])[:, [0, 1, 2, 4, 5]]
    aligned[:2] /= 100
    daily_drift = (aligned[:, -1] - aligned[:, 0]) / 5
    covariance = np.zeros((3, 3))
    for delta, length in zip(np.diff(aligned).T, [1, 1, 2, 1], strict=True):
        shock = delta - length * daily_drift
        covariance += np.outer(shock, shock) / length
    _check_vol_and_correlation(result, covariance * 250 / 3)


def test_history_template_is_deterministic_and_standalone() -> None:
    files = historical_template()
    assert files == historical_template()
    for data in files:
        assert len(read_table(data)) == 251
    result = historical_estimate(*files)
    assert result.changes == 250 and not result.warnings
    assert 0 < result.sigma_usd < 0.02 and 0 < result.sigma_eur < 0.02
    assert 0.05 < result.fx_vol < 0.2
    assert math.isfinite(result.rho_de + result.rho_dx + result.rho_ex)


def test_history_quality_controls() -> None:
    usd, eur, fx = _series(_USD), _series(_EUR), _series(_FX)
    with pytest.raises(ValueError, match="columns"):
        historical_estimate(b"date,value\n2025-01-01,3\n", eur, fx)
    with pytest.raises(ValueError, match="both date and rate"):
        historical_estimate(b"date,rate\n2025-01-02,\n", eur, fx)
    with pytest.raises(ValueError, match="Duplicate date"):
        historical_estimate(usd + b"2025-01-02,3\n", eur, fx)
    with pytest.raises(ValueError, match="FX history"):
        historical_estimate(usd, eur, _series((0.0,) * 6))
    with pytest.raises(ValueError, match="five common"):
        historical_estimate(b"date,rate\n2025-01-02,3\n", eur, fx)
    with pytest.raises(ValueError, match="rate units"):
        historical_estimate(usd, eur, fx, rate_percent=False)
    with pytest.raises(ValueError, match="no measurable"):
        historical_estimate(_series((1.0,) * 6), eur, fx)
    result = historical_estimate(usd, usd, fx)
    assert any("singular" in detail for detail in result.warnings)
