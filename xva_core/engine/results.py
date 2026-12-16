"""Portable outputs shared by the UI, Python API and reports."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, astuple, dataclass
from math import fsum

import numpy as np
from scipy.stats import t as student

from xva_core.capital import CapitalResult
from xva_core.curves import Market
from xva_core.domain import Book, Settings

from .credit import Weights
from .grid import Array, Grid

COMPONENTS = ("CVA", "DVA", "FVA", "MVA", "KVA")


@dataclass(frozen=True)
class Adjustments:
    """All entries are signed USD changes in value to the bank."""

    cva: float = 0.0
    dva: float = 0.0
    fva: float = 0.0
    mva: float = 0.0
    kva: float = 0.0

    @property
    def bilateral(self) -> float:
        return self.cva + self.dva

    @property
    def total(self) -> float:
        return fsum(astuple(self))

    def items(self) -> dict[str, float]:
        return dict(zip(COMPONENTS, astuple(self), strict=True))

    def __sub__(self, other: Adjustments) -> Adjustments:
        return Adjustments(*(x - y for x, y in zip(astuple(self), astuple(other), strict=True)))

    def __add__(self, other: Adjustments) -> Adjustments:
        return Adjustments(*(x + y for x, y in zip(astuple(self), astuple(other), strict=True)))


@dataclass(frozen=True)
class Estimate:
    """Uncertainty conditional on this model, sample scheme and time grid."""

    mean: float
    se: float
    lower: float
    upper: float
    pairs: int


def estimate(pairs: Array) -> Estimate:
    """Student interval on independent pair averages, never on individual paths."""
    mean = float(pairs.mean())
    se = float(pairs.std(ddof=1) / np.sqrt(len(pairs)))
    error = float(student.ppf(0.975, df=len(pairs) - 1)) * se
    return Estimate(mean, se, mean - error, mean + error, len(pairs))


@dataclass(frozen=True, eq=False)
class Profile:
    times: Array
    epe: Array
    ene: Array
    pfe95: Array
    pfe99: Array
    ee_se: Array
    average: float
    pairs: int
    pfe95_interval: tuple[Array, Array]

    @property
    def epe_interval(self) -> tuple[Array, Array]:
        """Pointwise 95% Student interval for mean positive exposure, floored at zero."""
        error = float(student.ppf(0.975, df=self.pairs - 1)) * self.ee_se
        return np.maximum(self.epe - error, 0), self.epe + error

    @property
    def peak(self) -> float:
        return float(self.pfe95.max())

    @property
    def peak_interval(self) -> tuple[float, float]:
        """Pointwise 95% sampling interval at the date of the peak."""
        i = self.pfe95.argmax()
        return float(self.pfe95_interval[0][i]), float(self.pfe95_interval[1][i])

    @property
    def peak_time(self) -> float:
        return float(self.times[self.pfe95.argmax()])


@dataclass(frozen=True, eq=False)
class TradeRisk:
    clean: float
    epe: Array
    ene: Array
    standalone_cva: float
    average: float


@dataclass(frozen=True, eq=False)
class CostBasis:
    """Discounted expectations at each integration point. Rows are the five cost drivers."""

    values: Array

    def contributions(self, w: Weights) -> Array:
        return self.values * np.stack((w.cva, w.dva, w.funding, w.im, w.capital))

    def price(self, w: Weights) -> Adjustments:
        return Adjustments(*map(float, self.contributions(w).sum(axis=1)))


@dataclass(frozen=True, eq=False)
class SetResult:
    counterparty: str
    profile: Profile
    xva: Adjustments
    unsecured_cva: float
    capital: CapitalResult
    basis: CostBasis
    contributions: Array
    vm_held: Array
    vm_posted: Array
    im: Array


@dataclass(frozen=True, eq=False)
class Result:
    book: Book
    market: Market
    settings: Settings
    grid: Grid
    profile: Profile
    unsecured: Profile
    gross: Profile
    trades: dict[str, TradeRisk]
    sets: dict[str, SetResult]
    names: dict[str, Profile]
    pair_costs: Array
    xva: Adjustments
    uncertainty: Estimate
    cva_uncertainty: Estimate
    batches: int

    @property
    def clean(self) -> float:
        return fsum(t.clean for t in self.trades.values())

    @property
    def adjusted(self) -> float:
        return self.clean + self.xva.total

    @property
    def ead(self) -> float:
        return fsum(s.capital.ead for s in self.sets.values())

    @property
    def unsecured_cva(self) -> float:
        return fsum(s.unsecured_cva for s in self.sets.values())

    @property
    def gross_cva(self) -> float:
        return fsum(t.standalone_cva for t in self.trades.values())

    @property
    def collateral_benefit(self) -> float:
        return self.xva.cva - self.unsecured_cva

    @property
    def netting_benefit(self) -> float:
        return self.unsecured_cva - self.gross_cva

    @property
    def run_id(self) -> str:
        return self.grid.fingerprint(self.settings)

    @property
    def valuation_id(self) -> str:
        """Fingerprint the economic state separately from the common scenario identifier."""
        source = (self.run_id, asdict(self.book), asdict(self.settings), asdict(self.market))
        return hashlib.sha256(json.dumps(source, sort_keys=True, default=str).encode()).hexdigest()

    @property
    def notional(self) -> float:
        return fsum(t.usd_notional(self.market.spot) for t in self.book.trades)
