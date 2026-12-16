"""Descriptive physical-measure estimates from aligned daily closing levels."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from io import StringIO

import numpy as np

from .imports import _date, _number
from .table import read_table


@dataclass(frozen=True)
class HistoricalEstimate:
    """Realized volatilities and correlations. No automatic pricing-model update."""

    observations: int
    start: str
    end: str
    sigma_usd: float
    sigma_eur: float
    fx_vol: float
    rho_de: float
    rho_dx: float
    rho_ex: float
    warnings: tuple[str, ...]

    @property
    def changes(self) -> int:
        return self.observations - 1


def _levels(data: bytes, name: str, rate_percent: bool) -> dict[str, float]:
    records = read_table(data)
    if set(records[0]) != {"date", "rate"}:
        raise ValueError(f"{name} history requires date and rate columns.")
    levels: dict[str, float] = {}
    for i, record in enumerate(records, start=1):
        day = _date(record["date"], f"{name} date")
        value = _number(record["rate"], f"{name} rate")
        if day is None or value is None:
            raise ValueError(f"{name} history requires both date and rate in observation {i}.")
        if day in levels:
            raise ValueError(f"Duplicate date in {name} history.")
        if name == "FX":
            if not 0.1 <= value <= 10:
                raise ValueError(
                    "FX history must contain positive USD-per-EUR levels from 0.1 to 10."
                )
        else:
            if rate_percent:
                value *= 0.01
            if not -0.25 <= value <= 0.50:
                raise ValueError(f"Check the rate units in {name} history.")
        levels[day] = value
    return levels


def historical_estimate(
    usd: bytes, eur: bytes, fx: bytes, rate_percent: bool = True
) -> HistoricalEstimate:
    """Estimate a daily covariance on common weekdays, scaling to 250 days.

    Rate levels are in percentage points by default. FX is always USD per EUR.
    On an interval of d weekdays, estimate daily drift on the common sample,
    subtract d times that drift and divide by sqrt(d) before pooling. On regular
    daily intervals this is the usual unbiased sample covariance.
    """
    if not isinstance(rate_percent, bool):
        raise ValueError("Choose percentage points or decimals for both rate histories.")
    series = (
        _levels(usd, "USD", rate_percent),
        _levels(eur, "EUR", rate_percent),
        _levels(fx, "FX", False),
    )
    common = set.intersection(*(set(data) for data in series))
    days = sorted(day for day in common if date.fromisoformat(day).weekday() < 5)
    if len(days) < 5:
        raise ValueError("Supply at least five common weekday levels across all three files.")
    notes: list[str] = []
    if any(len(data) > len(common) for data in series):
        notes.append("Only shared dates enter the estimate. Unmatched observations were excluded.")
    if len(days) != len(common):
        notes.append("Weekend observations were excluded.")
    if len(days) <= 250:
        notes.append("Fewer than 250 common changes. Annualized estimates may be unstable.")

    levels = np.array([[data[day] for data in series] for day in days])
    levels[:, 2] = np.log(levels[:, 2])
    changes = np.diff(levels, axis=0)
    dates = np.array(days, dtype="datetime64[D]")
    dt = np.busday_count(dates[:-1], dates[1:])[:, None]
    if np.any(dt != 1):
        notes.append("Gaps use weekday counts without a holiday calendar. No levels were filled.")
    drift = changes.sum(axis=0) / dt.sum()
    residual = (changes - dt * drift) / np.sqrt(dt)
    covariance = residual.T @ residual * (250 / (len(changes) - 1))
    sigma = np.sqrt(np.diag(covariance))
    if np.any(sigma < 1e-12):
        raise ValueError("A series has no measurable variation. Its correlation is undefined.")
    rho = np.clip(covariance / np.outer(sigma, sigma), -1.0, 1.0)
    if np.linalg.eigvalsh(rho)[0] < 1e-8:
        notes.append("The estimated correlation matrix is nearly singular. Check the series.")
    return HistoricalEstimate(
        len(days),
        days[0],
        days[-1],
        float(sigma[0]),
        float(sigma[1]),
        float(sigma[2]),
        float(rho[0, 1]),
        float(rho[0, 2]),
        float(rho[1, 2]),
        tuple(notes),
    )


def historical_template() -> tuple[bytes, bytes, bytes]:
    """Synthetic USD, EUR and FX CSVs in that order. Both rates are in percent."""
    rng = np.random.default_rng(90731)
    daily = rng.multivariate_normal(
        np.zeros(3),
        [[1.0, 0.42, -0.16], [0.42, 1.0, 0.19], [-0.16, 0.19, 1.0]],
        size=250,
        method="cholesky",
    )
    shocks = daily * np.array([0.008, 0.0065, 0.085]) / np.sqrt(250)
    levels = np.vstack([np.zeros(3), np.cumsum(shocks, axis=0)])
    levels[:, :2] = (levels[:, :2] + [0.037, 0.021]) * 100
    levels[:, 2] = 1.095 * np.exp(levels[:, 2])
    days = np.busday_offset(np.datetime64("2026-09-30"), np.arange(-250, 1))

    def encode(column: int) -> bytes:
        stream = StringIO()
        writer = csv.writer(stream)
        writer.writerow(("date", "rate"))
        writer.writerows((str(t), f"{x:.9f}") for t, x in zip(days, levels[:, column], strict=True))
        return stream.getvalue().encode("utf-8")

    return encode(0), encode(1), encode(2)
