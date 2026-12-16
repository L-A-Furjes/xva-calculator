"""Market snapshot, convention checks and calibration orchestration."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from dataclasses import field as dc_field
from itertools import pairwise

from numpy.typing import ArrayLike

from .credit import CreditQuotes, bootstrap_cds
from .rates import Nodes, OISCurve, _grid, _shift, bootstrap_ois
from .swaptions import FitPoint, HWFit, fit_hw

DEMO = "Synthetic Demo"
SNAPSHOT = "Local Market Snapshot"
CUSTOM = "Custom Market Data"

# Family names declare the index on both legs for compatible OIS swaptions.
UNITS = {
    "OIS_USD": "rate",
    "OIS_EUR": "rate",
    "FX_SPOT": "USD/EUR",
    "FX_FORWARD": "USD/EUR",
    "FX_VOL": "vol",
    "CDS_CP": "spread",
    "CDS_BANK": "spread",
    "SWAPTION_SOFR": "rate/sqrt(yr)",
    "SWAPTION_ESTR": "rate/sqrt(yr)",
    "SWAPTION_USD": "rate/sqrt(yr)",
    "SWAPTION_EUR_IBOR": "rate/sqrt(yr)",
}


def tenor_years(tenor: str) -> float:
    """Map a nominal tenor to the model clock. No silent date inference."""
    token = re.fullmatch(r"([1-9][0-9]{0,3})([WDMY])", tenor)
    if not token:
        raise ValueError("Use a positive D, W, M or Y tenor such as 3M or 5Y.")
    size, unit = token.groups()
    years = int(size) / {"D": 365.0, "W": 365 / 7, "M": 12.0, "Y": 1.0}[unit]
    if years > 50:
        raise ValueError("Market tenors above 50 years are unsupported.")
    return years


@dataclass(frozen=True)
class Quote:
    """One normalized quote and its provenance. Missing values remain None."""

    family: str
    tenor: str
    swap: str
    value: float | None = dc_field(repr=False)
    unit: str
    source: str
    review: str
    update_date: str | None
    end_date: str | None = None
    ticker: str | None = dc_field(default=None, repr=False)
    field: str | None = None
    check: str | None = None
    raw_used: float | None = dc_field(default=None, repr=False)
    raw_unit: str | None = None
    capture_date: str | None = None
    capture_time: str | None = None
    time_zone: str | None = None

    @property
    def time(self) -> float:
        return 0.0 if self.family == "FX_SPOT" else tenor_years(self.tenor)


@dataclass(frozen=True)
class FXPoint:
    """Market and reference values at a quoted FX maturity."""

    time: float
    observed: float
    fitted: float


@dataclass(frozen=True)
class ATMVols:
    """EUR/USD at-the-money Black volatilities by expiry, with delivery at expiry.

    The model calibrates to this strip. The assumed flag marks the fallback
    used when the source has no FX volatility at all.
    """

    times: Nodes
    vols: Nodes
    assumed: bool = False

    def __post_init__(self) -> None:
        _grid(self.times, self.vols)
        if min(self.vols) <= 0:
            raise ValueError("FX volatilities must be positive.")

    def bumped(self, shift: ArrayLike, scale: float = 1.0) -> ATMVols:
        """Scale, then shift the quotes. The spot volatility is bootstrapped again."""
        return replace(self, vols=_shift(tuple(scale * v for v in self.vols), shift))


@dataclass(frozen=True)
class QualityRow:
    family: str
    rows: int
    available: int
    pending: int
    use: str


@dataclass(frozen=True)
class Market:
    """Immutable set of curves, calibrated dynamics, quotes and quality notices.

    Replacing a model input for risk leaves the observed quotes and original
    calibration diagnostics intact. Never use a shocked object as a new snapshot.
    """

    as_of: str
    source: str
    usd: OISCurve = dc_field(repr=False)
    eur: OISCurve = dc_field(repr=False)
    cpty: CreditQuotes = dc_field(repr=False)
    bank: CreditQuotes = dc_field(repr=False)
    spot: float = dc_field(repr=False)
    fx_atm: ATMVols = dc_field(repr=False)
    usd_hw: HWFit = dc_field(repr=False)
    eur_hw: HWFit = dc_field(repr=False)
    quotes: tuple[Quote, ...] = dc_field(repr=False)
    warnings: tuple[str, ...] = ()

    @property
    def private(self) -> bool:
        return self.source != DEMO

    @property
    def available(self) -> int:
        return sum(q.value is not None for q in self.quotes)

    def fx_forward(self, t: float) -> float:
        """USD per EUR with zero cross-currency basis."""
        return self.spot * self.eur.df(t) / self.usd.df(t)

    @property
    def fx_forwards(self) -> tuple[FXPoint, ...]:
        """Outright observations versus the two-curve parity reference."""
        return tuple(
            FXPoint(q.time, q.value, self.fx_forward(q.time))
            for q in self.quotes
            if q.family == "FX_FORWARD" and q.value is not None
        )

    @property
    def quality(self) -> tuple[QualityRow, ...]:
        uses = {
            "OIS_USD": "USD SOFR curve",
            "OIS_EUR": "EUR €STR curve",
            "FX_SPOT": "USD per EUR",
            "FX_FORWARD": "Parity comparison",
            "FX_VOL": "Spot volatility",
            "CDS_CP": "Counterparty credit",
            "CDS_BANK": "Bank credit",
            "SWAPTION_SOFR": self.usd_hw.status,
            "SWAPTION_ESTR": self.eur_hw.status,
            "SWAPTION_USD": "Unconfirmed basis",
            "SWAPTION_EUR_IBOR": "IBOR display only",
        }
        grouped: dict[str, list[Quote]] = defaultdict(list)
        for q in self.quotes:
            grouped[q.family].append(q)
        results = []
        for family, rows in grouped.items():
            n = sum(q.value is not None for q in rows)
            pending = sum(q.review == "Pending" and q.value is not None for q in rows)
            results.append(
                QualityRow(family, len(rows), n, pending, uses[family] if n else "Missing")
            )
        return tuple(results)


def _validate(q: Quote) -> None:
    if q.family not in UNITS:
        raise ValueError("Unknown quote family. Use the market template.")
    if q.unit != UNITS[q.family]:
        raise ValueError(f"{q.family} requires the unit {UNITS[q.family]}.")
    if q.family == "FX_SPOT" and q.tenor != "SPOT":
        raise ValueError("FX spot must have tenor SPOT.")
    if q.family.startswith("SWAPTION"):
        tenor_years(q.swap)
    elif q.swap:
        raise ValueError("Only a swaption quote can have a swap tenor.")
    if not q.source or not q.review:
        raise ValueError("Every observation requires a source and review status.")
    if q.value is None:
        return
    if not math.isfinite(q.value):
        raise ValueError("Market values must be finite.")
    if q.unit == "rate" and not -0.25 <= q.value <= 0.50:
        raise ValueError("OIS rates must be decimals in [-0.25, 0.50].")
    if q.unit == "spread" and not 0 <= q.value <= 1:
        raise ValueError("CDS spreads must be decimals in [0, 1].")
    if q.unit == "USD/EUR" and not 0.1 <= q.value <= 10:
        raise ValueError("Provide positive EUR/USD outrights between 0.1 and 10 USD per EUR.")
    if q.unit == "vol" and not 0 < q.value <= 1:
        raise ValueError("FX ATM volatility must be a positive decimal up to 1.")
    if q.unit == "rate/sqrt(yr)" and not 0 < q.value <= 0.20:
        raise ValueError("Normal volatilities must be positive decimals up to 0.20.")


def build_market(
    rows: tuple[Quote, ...], as_of: str, source: str, warnings: tuple[str, ...] = ()
) -> Market:
    """Validate normalized data before admitting the market to the pricing engine."""
    grouped: dict[str, list[Quote]] = defaultdict(list)
    keys = set()
    for q in rows:
        _validate(q)
        key = (q.family, round(q.time, 10), round(tenor_years(q.swap), 10) if q.swap else 0)
        if key in keys:
            raise ValueError(f"Duplicate market maturity in {q.family}.")
        keys.add(key)
        grouped[q.family].append(q)
    for group in grouped.values():
        group.sort(key=lambda q: (q.time, tenor_years(q.swap) if q.swap else 0))

    notes = list(warnings)
    missing = sum(q.value is None for q in rows)
    pending = sum(q.value is not None and q.review == "Pending" for q in rows)
    if missing:
        notes.append(f"{missing} observations are missing. Only populated quotes enter the fit.")
    if pending:
        notes.append(f"{pending} available observations are pending review.")

    def values(family: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
        valid = [(q.time, q.value) for q in grouped[family] if q.value is not None]
        if not valid:
            raise ValueError(f"At least one valid {family} observation is required.")
        if len(valid) == 1 and family != "FX_SPOT":
            notes.append(f"Only one {family} pillar is available. The final segment extends flat.")
        return tuple(t for t, _ in valid), tuple(v for _, v in valid)

    usd = bootstrap_ois(*values("OIS_USD"))
    eur = bootstrap_ois(*values("OIS_EUR"))
    cpty = CreditQuotes(*values("CDS_CP"))
    bank = CreditQuotes(*values("CDS_BANK"))
    for name, credit in (("Counterparty", cpty), ("Bank", bank)):
        try:
            bootstrap_cds(credit.times, credit.spreads, 0.40, usd)
        except ValueError as exc:
            raise ValueError(f"{name} curve failed the 40% recovery check. {exc}") from exc

    spot = values("FX_SPOT")[1][0]
    if any(q.value is not None for q in grouped["FX_VOL"]):
        fx_atm = ATMVols(*values("FX_VOL"))
    else:
        fx_atm = ATMVols((1.0,), (0.10,), assumed=True)
        notes.append("No ATM FX volatilities. The model assumes 10% at every expiry.")
    total_var = [t * v**2 for t, v in zip(fx_atm.times, fx_atm.vols, strict=True)]
    if any(right < left - 1e-12 for left, right in pairwise(total_var)):
        notes.append("ATM FX total variance falls across maturities. Check input conventions.")
    if not any(q.value is not None for q in grouped["FX_FORWARD"]):
        notes.append("No outright forwards available for the parity comparison.")

    def calibrate(
        currency: str, curve: OISCurve, index: str, ref: str, alt: str, basis: str
    ) -> HWFit:
        if grouped[ref] and grouped[alt]:
            raise ValueError(f"Mixed swaption conventions for {currency}. Provide a single basis.")
        quotes = grouped[alt] or grouped[ref]
        points = (FitPoint(q.time, tenor_years(q.swap), q.value) for q in quotes)
        result = fit_hw(
            curve, points, currency, basis if grouped[alt] else index, synthetic=source == DEMO
        )
        if not result.calibrated or result.at_bound:
            notes.append(result.reason)
        if result.rmse_bp is not None:
            vols = [p.observed for p in result.points if p.observed is not None]
            rms = math.sqrt(sum(v**2 for v in vols) / len(vols))
            if result.rmse_bp > 0.25 * rms * 1e4:
                notes.append(f"{currency} vol RMSE exceeds 25% of quote RMS. Review the fit.")
        return result

    usd_hw = calibrate("USD", usd, "SOFR", "SWAPTION_SOFR", "SWAPTION_USD", "Unconfirmed USD")
    eur_hw = calibrate("EUR", eur, "€STR", "SWAPTION_ESTR", "SWAPTION_EUR_IBOR", "EUR IBOR")
    ordered = tuple(q for key in UNITS for q in grouped[key])
    market = Market(
        as_of, source, usd, eur, cpty, bank, spot, fx_atm, usd_hw, eur_hw, ordered, tuple(notes)
    )
    if any(abs(point.observed / point.fitted - 1) > 0.10 for point in market.fx_forwards):
        raise ValueError(
            "FX forward differs by over 10% from parity. Check quotation direction and units."
        )
    return market
