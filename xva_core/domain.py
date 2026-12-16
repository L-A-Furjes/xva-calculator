"""Immutable economic terms. Amounts are in currency units, rates in decimals."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from numbers import Real
from typing import Literal

# A date key, separate from the unrounded contractual accrual fraction.
EVENT_DECIMALS = 11
PRODUCTS = {"IRS": "Interest rate swap", "FX": "FX forward", "SWPT": "Swaption"}


def event_year(t: float) -> float:
    """Use the same nearest-even rounding as NumPy's vectorised time grid."""
    scale = 10**EVENT_DECIMALS
    return round(float(t) * scale) / scale


def number(name: str, value: float, low: float, high: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < low
        or value > high
    ):
        raise ValueError(f"{name} must be a finite number between {low:g} and {high:g}.")


def label(name: str, value: str, limit: int = 48) -> None:
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= limit
        or value != value.strip()
        or not re.fullmatch(r"[^\W_][\w .&'()/+-]*", value)
    ):
        raise ValueError(
            f"Use a short {name} starting with a letter or digit (up to {limit} characters)."
        )


@dataclass(frozen=True)
class Trade:
    """Bank pays fixed, buys EUR or holds the option for direction +1.

    Maturity is time from today. A swaption expires when its swap starts. The
    holder of a payer may then pay the strike until maturity.
    """

    id: str
    product: Literal["IRS", "FX", "SWPT"]
    counterparty: str
    netting_set: str
    currency: Literal["USD", "EUR"]
    notional: float
    maturity: float
    strike: float
    direction: int
    frequency: float = 0.5
    start: float = 0.0
    option: Literal["", "Payer", "Receiver"] = ""

    def __post_init__(self) -> None:
        label("trade ID", self.id, 32)
        label("counterparty", self.counterparty)
        label("netting set", self.netting_set, 32)
        if self.product not in PRODUCTS or self.currency not in ("USD", "EUR"):
            raise ValueError("Choose IRS, FX or SWPT and a USD or EUR notional.")
        if self.option not in (("Payer", "Receiver") if self.product == "SWPT" else ("",)):
            raise ValueError("Set the option to Payer or Receiver for a swaption only.")
        if type(self.direction) is not int or self.direction not in (-1, 1):
            raise ValueError("Direction must be +1 or -1.")
        number("Notional", self.notional, 0.01, 1e12)
        number("Maturity in years", self.maturity, 1 / 366, 50)
        number("Start in years", self.start, 0, self.maturity)
        if self.start >= self.maturity - 1e-8:
            raise ValueError("Start must precede maturity.")
        number("Frequency in years", self.frequency, 1 / 12, 1)
        if self.product == "FX":
            if self.currency != "EUR" or self.start != 0:
                raise ValueError("EUR/USD forwards require an EUR notional and start at zero.")
            number("Outright strike", self.strike, 0.0001, 100)
        else:
            number("Fixed coupon", self.strike, -0.5, 1)
        if self.product == "SWPT":
            number("Expiry in years", self.start, 1 / 366, self.maturity)

    @property
    def side(self) -> str:
        if self.product == "IRS":
            return "Pay fixed" if self.direction == 1 else "Receive fixed"
        if self.product == "SWPT":
            return ("Buy " if self.direction == 1 else "Sell ") + self.option.lower()
        return "Buy EUR" if self.direction == 1 else "Sell EUR"

    def usd_notional(self, spot: float) -> float:
        return self.notional * (1 if self.currency == "USD" else spot)


@dataclass(frozen=True)
class CSA:
    """Two-way USD variation margin and symmetric segregated cash IM per set."""

    margined: bool = False
    threshold: float = 0
    mta: float = 0
    frequency_days: int = 1
    mpor_days: int = 10
    im: float = 0

    def __post_init__(self) -> None:
        if not isinstance(self.margined, bool):
            raise ValueError("Margined must be true or false.")
        for attr in ("threshold", "mta", "im"):
            number(attr.upper(), getattr(self, attr), 0, 1e12)
        for attr, minimum in (("frequency_days", 1), ("mpor_days", 0)):
            days = getattr(self, attr)
            if type(days) is not int or not minimum <= days <= 250:
                raise ValueError(f"{attr} must be an integer from {minimum} to 250.")
        if not self.margined and (self.threshold or self.mta or self.im):
            raise ValueError("An unsecured agreement cannot carry VM terms or IM.")


@dataclass(frozen=True)
class Credit:
    """Apply a parallel spread shift to the reference CDS strip before calibration."""

    spread_bp: float = 0
    recovery: float = 0.4

    def __post_init__(self) -> None:
        number("CDS shift (bp)", self.spread_bp, -10000, 10000)
        number("Recovery", self.recovery, 0, 0.99)


@dataclass(frozen=True)
class Agreement:
    name: str
    counterparty: str
    csa: CSA = field(default_factory=CSA)

    def __post_init__(self) -> None:
        label("netting set", self.name, 32)
        label("counterparty", self.counterparty)
        if not isinstance(self.csa, CSA):
            raise ValueError("Each agreement requires valid CSA terms.")


@dataclass(frozen=True)
class Book:
    """A set belongs to exactly one name. Credit terms apply across a name's sets."""

    name: str
    trades: tuple[Trade, ...]
    agreements: tuple[Agreement, ...]
    credits: tuple[tuple[str, Credit], ...]

    def __post_init__(self) -> None:
        label("portfolio name", self.name)
        if len({t.id for t in self.trades}) != len(self.trades):
            raise ValueError("Trade IDs must be unique.")
        if len(dict(self.credits)) != len(self.credits):
            raise ValueError("Duplicate counterparty credit settings.")
        for name, credit in self.credits:
            label("counterparty", name)
            if not isinstance(credit, Credit):
                raise ValueError("Invalid credit settings.")
        by_set = {s.name: s.counterparty for s in self.agreements}
        if len(by_set) != len(self.agreements):
            raise ValueError("Each netting set must have one agreement and one counterparty.")
        if set(by_set.values()) != set(dict(self.credits)):
            raise ValueError("Define credit settings for each counterparty.")
        for trade in self.trades:
            if by_set.get(trade.netting_set) != trade.counterparty:
                raise ValueError(f"{trade.id} does not match the owner of its netting set.")

    @property
    def active(self) -> tuple[Agreement, ...]:
        keys = {t.netting_set for t in self.trades}
        return tuple(a for a in self.agreements if a.name in keys)

    def for_set(self, name: str) -> tuple[Trade, ...]:
        return tuple(t for t in self.trades if t.netting_set == name)

    def agreement(self, name: str) -> Agreement:
        return next(a for a in self.agreements if a.name == name)

    def with_terms(self, agreement: Agreement, credit: Credit) -> Book:
        others = tuple(a for a in self.agreements if a.name != agreement.name)
        credits = dict(self.credits)
        credits[agreement.counterparty] = credit
        if agreement.name in {a.name for a in self.agreements}:
            agreements = tuple(
                agreement if a.name == agreement.name else a for a in self.agreements
            )
        else:
            agreements = others + (agreement,)
        return replace(self, agreements=agreements, credits=tuple(credits.items()))

    def with_trade(self, trade: Trade, *, replace_id: str | None = None) -> Book:
        if replace_id is None:
            return replace(self, trades=(*self.trades, trade))
        if not any(t.id == replace_id for t in self.trades):
            raise ValueError("Select an existing trade to edit.")
        return replace(self, trades=tuple(trade if t.id == replace_id else t for t in self.trades))


@dataclass(frozen=True)
class Settings:
    """Simulation and transfer-pricing assumptions. No bank default component in funding."""

    paths: int = 2048
    seed: int = 1729
    steps_per_year: int = 12
    rho_de: float = 0.45
    rho_dx: float = -0.18
    rho_ex: float = 0.12
    bank_recovery: float = 0.40
    funding: float = 0.0035
    im_funding: float = 0.0040
    capital_ratio: float = 0.08
    hurdle: float = 0.10
    a_usd: float | None = None
    a_eur: float | None = None
    sigma_usd: float | None = None
    sigma_eur: float | None = None
    fx_vol: float | None = None

    def __post_init__(self) -> None:
        if type(self.paths) is not int or self.paths < 4 or self.paths % 2:
            raise ValueError("Use an even number of paths, at least four.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer.")
        if type(self.steps_per_year) is not int or not 1 <= self.steps_per_year <= 250:
            raise ValueError("Use 1 to 250 exposure intervals per year.")
        for attr in ("rho_de", "rho_dx", "rho_ex"):
            number(attr, getattr(self, attr), -1, 1)
        number("Bank recovery", self.bank_recovery, 0, 0.99)
        for attr in ("funding", "im_funding", "capital_ratio", "hurdle"):
            number(attr, getattr(self, attr), 0, 1)
        for attr in ("a_usd", "a_eur", "sigma_usd", "sigma_eur", "fx_vol"):
            value = getattr(self, attr)
            if value is not None:
                number(attr, value, 0.0001 if attr.startswith("a_") else 0, 4)
