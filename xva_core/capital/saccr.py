"""Basel CRE52 for one enforceable bilateral netting set, reported in USD.

The calculation takes today's marks and exchanged collateral as inputs. It does
not use the simulated exposure distribution. See guide/capital.md for scope.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import exp, expm1, fsum, isfinite, log, sqrt
from numbers import Real
from typing import ClassVar, Literal

from scipy.special import ndtr

from xva_core.domain import CSA, Trade, event_year

_DAYS_PER_YEAR = 250
_MIN_YEARS = 10 / _DAYS_PER_YEAR
_MULTIPLIER_FLOOR = 0.05
OPTION_VOL = 0.5
_LOWEST_RATE = 0.001


@dataclass(frozen=True)
class Leg:
    """Trade-level inputs to a hedging set, before any offsetting."""

    trade_id: str
    asset_class: Literal["IR", "FX"]
    hedging_set: str
    bucket: int | None
    delta: float
    duration: float | None
    notional_usd: float
    adjusted_notional: float
    maturity_factor: float
    effective_notional: float
    supervisory_factor: float


@dataclass(frozen=True)
class HedgingSet:
    """Signed USD bucket sums for IR, or one signed net notional for FX."""

    asset_class: Literal["IR", "FX"]
    hedging_set: str
    buckets: tuple[float, ...]
    effective_notional: float
    supervisory_factor: float
    addon: float


@dataclass(frozen=True)
class CapitalResult:
    """The contractual breakdown plus the full unmargined comparison if applicable.

    The cap applies to EAD only. RC, PFE and the add-on always describe the
    treatment in this record, even when the unmargined comparison binds.
    """

    mtm: float
    vm: float
    nica: float
    mpor_days: int | None
    legs: tuple[Leg, ...]
    hedging_sets: tuple[HedgingSet, ...]
    rc: float
    addon: float
    multiplier: float
    unmargined: CapitalResult | None = None
    alpha: ClassVar[float] = 1.4

    @property
    def margined(self) -> bool:
        return self.mpor_days is not None

    @property
    def collateral(self) -> float:
        return self.vm + self.nica

    @property
    def pfe(self) -> float:
        return self.multiplier * self.addon

    @property
    def uncapped_ead(self) -> float:
        return self.alpha * (self.rc + self.pfe)

    @property
    def unmargined_ead(self) -> float:
        return self.unmargined.uncapped_ead if self.unmargined else self.uncapped_ead

    @property
    def capped(self) -> bool:
        return self.uncapped_ead > self.unmargined_ead

    @property
    def ead(self) -> float:
        return min(self.uncapped_ead, self.unmargined_ead)


def supervisory_deltas(trades: Sequence[Trade], forwards: Mapping[str, float]) -> dict[str, float]:
    """CRE52.38–40. Signed unit deltas, with Black's formula at a 50% volatility for options.

    Supply the forward swap rate of each swaption. A payer is a call on that rate.
    FAQ2 of CRE52.40 asks for one shift per currency when a rate or strike is not
    positive. It starts at 0.10% here, as in Article 5 of EU Regulation 2021/931.
    Pass a whole book so that every set uses the same shift.
    """
    lowest: dict[str, float] = {}
    for t in trades:
        if t.product == "SWPT":
            rate = _finite(forwards.get(t.id), f"Forward swap rate for {t.id}")
            lowest[t.currency] = min(rate, t.strike, lowest.get(t.currency, rate))
    deltas = {}
    for t in trades:
        delta = float(t.direction)
        if t.product == "SWPT":
            shift = max(_LOWEST_RATE - lowest[t.currency], 0.0)
            deviation = OPTION_VOL * sqrt(event_year(t.start))
            d = log((forwards[t.id] + shift) / (t.strike + shift)) / deviation + deviation / 2
            side = 1 if t.option == "Payer" else -1
            delta *= side * float(ndtr(side * d))
        deltas[t.id] = delta
    return deltas


def _leg(trade: Trade, spot: float, mpor_days: int | None, delta: float) -> Leg:
    # CRE52.48–53. Both risk classes use a maturity factor. A swaption settles
    # into its swap, so its maturity is the last swap payment (CRE52.31).
    end = event_year(trade.maturity)
    if mpor_days is None:
        mf = sqrt(min(max(end, _MIN_YEARS), 1.0))
    else:
        mf = 1.5 * sqrt(mpor_days / _DAYS_PER_YEAR)

    notional = trade.usd_notional(spot)
    if trade.product != "FX":
        # CRE52.34. An equivalent exponential difference avoids cancellation
        # for short accrual periods, especially on forward-starting swaps.
        start = event_year(trade.start)
        sd = -exp(-0.05 * start) * expm1(-0.05 * (end - start)) / 0.05
        duration = max(sd, _MIN_YEARS)
        adjusted = notional * duration
        return Leg(
            trade_id=trade.id,
            asset_class="IR",
            hedging_set=trade.currency,
            bucket=1 if end < 1 else 2 if end <= 5 else 3,
            delta=delta,
            duration=duration,
            notional_usd=notional,
            adjusted_notional=adjusted,
            maturity_factor=mf,
            effective_notional=delta * adjusted * mf,
            supervisory_factor=0.005,
        )

    # CRE52.35. Convert the foreign principal at today's spot.
    return Leg(
        trade_id=trade.id,
        asset_class="FX",
        hedging_set="EUR/USD",
        bucket=None,
        delta=delta,
        duration=None,
        notional_usd=notional,
        adjusted_notional=notional,
        maturity_factor=mf,
        effective_notional=delta * notional * mf,
        supervisory_factor=0.04,
    )


def _aggregate(legs: list[Leg]) -> HedgingSet:
    """CRE52.57 and 52.59. All the legs here share one hedging set."""
    first = legs[0]
    if first.asset_class == "IR":
        buckets = tuple(
            fsum(leg.effective_notional for leg in legs if leg.bucket == i) for i in (1, 2, 3)
        )
        a, b, c = buckets
        effective = sqrt(a * a + b * b + c * c + 1.4 * (a * b + b * c) + 0.6 * a * c)
    else:
        buckets = ()
        effective = fsum(leg.effective_notional for leg in legs)

    return HedgingSet(
        asset_class=first.asset_class,
        hedging_set=first.hedging_set,
        buckets=buckets,
        effective_notional=effective,
        supervisory_factor=first.supervisory_factor,
        addon=abs(effective) * first.supervisory_factor,
    )


def _calculate(
    trades: Sequence[Trade],
    mtm: float,
    csa: CSA,
    spot: float,
    vm: float,
    mpor_days: int | None,
    deltas: Mapping[str, float],
    unmargined: CapitalResult | None = None,
) -> CapitalResult:
    legs = tuple(_leg(t, spot, mpor_days, deltas[t.id]) for t in trades)
    groups: dict[str, list[Leg]] = defaultdict(list)
    for leg in legs:
        groups[leg.hedging_set].append(leg)
    hedging_sets = tuple(_aggregate(group) for group in groups.values())
    addon = fsum(group.addon for group in hedging_sets)

    # CRE52.10, 52.17–19. The bank's own segregated IM is bankruptcy remote.
    nica = csa.im
    net = mtm - (vm + nica)
    floor = csa.threshold + csa.mta - nica if mpor_days is not None else 0.0
    rc = max(0.0, net, floor)

    # CRE52.23. Avoid exponentiating a positive number or dividing by zero.
    # When the add-on vanishes, use the fixed-net limit as it approaches zero.
    if net >= 0:
        multiplier = 1.0
    elif addon == 0:
        multiplier = _MULTIPLIER_FLOOR
    else:
        weight = 1 - _MULTIPLIER_FLOOR
        multiplier = _MULTIPLIER_FLOOR + weight * exp(net / (2 * weight * addon))
    result = CapitalResult(
        mtm, vm, nica, mpor_days, legs, hedging_sets, rc, addon, multiplier, unmargined
    )
    if not isfinite(net) or not isfinite(result.uncapped_ead):
        raise ValueError("SA-CCR amounts exceed the numerical range.")
    return result


def _finite(value: float | None, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number.")
    return float(value)


def saccr(
    trades: Sequence[Trade],
    mtms: Mapping[str, float],
    csa: CSA,
    spot: float,
    vm: float,
    deltas: Mapping[str, float] | None = None,
) -> CapitalResult:
    """Calculate EAD for one active set under one bilateral USD cash agreement.

    Pass signed clean USD marks by trade ID, USD per EUR spot, and current
    settled VM (positive when received by the bank, negative when posted).
    A set with swaptions also needs their supervisory_deltas.
    Sum final EADs across separate sets. No collateral is shared between sets.
    """
    if not trades:
        raise ValueError("SA-CCR requires a non-empty netting set.")
    if len({(t.counterparty, t.netting_set) for t in trades}) != 1:
        raise ValueError("Calculate SA-CCR separately for each legal netting set.")
    if len({t.id for t in trades}) != len(trades):
        raise ValueError("SA-CCR requires unique trade IDs.")
    spot = _finite(spot, "EUR/USD spot")
    if spot <= 0:
        raise ValueError("EUR/USD spot must be positive.")
    vm = _finite(vm, "Settled VM")
    if vm and not csa.margined:
        raise ValueError("An unsecured netting set cannot have variation margin.")
    if deltas is None:
        deltas = supervisory_deltas(trades, {})
    for trade in trades:
        if trade.id not in mtms:
            raise ValueError(f"Missing USD mark for {trade.id}.")
        if trade.id not in deltas:
            raise ValueError(f"Missing supervisory delta for {trade.id}.")
    try:
        mtm = fsum(_finite(mtms[t.id], f"MTM for {t.id}") for t in trades)
    except OverflowError as exc:
        raise ValueError("SA-CCR marks exceed the numerical range.") from exc

    # CRE52.2. The comparison retains NICA but excludes VM and the call floor.
    unmargined = _calculate(trades, mtm, csa, spot, 0.0, None, deltas)
    if not csa.margined:
        return unmargined
    # CRE52.50–51. Liquid, regularly marked bilateral trades without disputes.
    floor = max(9 + csa.frequency_days, 20 if len(trades) > 5000 else 10)
    # Input is the post-default close-out lag. On a business-day clock
    # the prior margin observation can be up to f-1 days old (CRE50.19).
    period = csa.mpor_days + csa.frequency_days - 1
    return _calculate(trades, mtm, csa, spot, vm, max(period, floor), deltas, unmargined)
