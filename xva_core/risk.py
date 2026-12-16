"""Common-random-number scenarios. Shocks apply to quotes in the units below."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from xva_core.curves import Market, OISCurve
from xva_core.domain import Settings
from xva_core.engine.credit import credit_curves, model_for, weights
from xva_core.engine.results import Adjustments, Profile, Result
from xva_core.engine.valuation import value


@dataclass(frozen=True)
class Shock:
    name: str
    unit: str
    usd_bp: float = 0
    eur_bp: float = 0
    twist_bp: float = 0
    cp_bp: float = 0
    bank_bp: float = 0
    spot_pct: float = 0
    fx_vol_pp: float = 0
    vol_pct: float = 0
    usd_sigma_bp: float = 0
    eur_sigma_bp: float = 0
    funding_bp: float = 0
    im_bp: float = 0
    recovery_pp: float = 0
    corr_points: float = 0
    usd_bucket: float | None = None
    cp_bucket: float | None = None
    eur_bucket: float | None = None
    bank_bucket: float | None = None
    fx_bucket: float | None = None
    client_name: str | None = None

    @property
    def requires_paths(self) -> bool:
        return any(
            (
                self.usd_bp,
                self.eur_bp,
                self.twist_bp,
                self.spot_pct,
                self.fx_vol_pp,
                self.vol_pct,
                self.usd_sigma_bp,
                self.eur_sigma_bp,
                self.corr_points,
            )
        )


STRESSES = (
    Shock("Parallel rates", "Both curves +100 bp", usd_bp=100, eur_bp=100),
    Shock("Steepener", "USD −50 to +50 bp", twist_bp=50),
    Shock("Flattener", "USD +50 to −50 bp", twist_bp=-50),
    Shock("Credit widening", "Clients +75 bp", cp_bp=75),
    Shock("Credit tightening", "Clients −20 bp", cp_bp=-20),
    Shock("EUR appreciation", "Spot +10%", spot_pct=10),
    Shock("EUR depreciation", "Spot −10%", spot_pct=-10),
    Shock("Volatility spike", "All σ +40% relative", vol_pct=40),
    Shock("Funding squeeze", "Both spreads +75 bp", funding_bp=75, im_bp=75),
    Shock("Counterparty deterioration", "Clients +150 bp, R −10 pp", cp_bp=150, recovery_pp=-10),
    Shock(
        "Combined stress",
        "USD +75 bp, CDS +100 bp, FX −8%, σ +30%, funding +50 bp",
        usd_bp=75,
        cp_bp=100,
        spot_pct=-8,
        vol_pct=30,
        funding_bp=50,
    ),
    # Falling rates with wider credit. The receivers gain exposure as the names weaken.
    Shock(
        "Flight to quality",
        "USD −75 bp, CDS +100 bp, FX −8%, σ +30%, funding +50 bp",
        usd_bp=-75,
        cp_bp=100,
        spot_pct=-8,
        vol_pct=30,
        funding_bp=50,
    ),
)

GREEKS = (
    Shock("USD IR01", "USD OIS +1 bp", usd_bp=1),
    Shock("EUR IR01", "EUR OIS +1 bp", eur_bp=1),
    Shock("Client CS01", "CDS +1 bp", cp_bp=1),
    Shock("Bank CS01", "CDS +1 bp", bank_bp=1),
    Shock("FX delta", "Spot +1%", spot_pct=1),
    Shock("FX vega", "ATM vols +1 pp", fx_vol_pp=1),
    Shock("USD rate vol", "σ USD +1 bp", usd_sigma_bp=1),
    Shock("EUR rate vol", "σ EUR +1 bp", eur_sigma_bp=1),
    Shock("Funding", "Liquidity +1 bp", funding_bp=1),
    Shock("IM funding", "IM spread +1 bp", im_bp=1),
    Shock("Client recovery", "Recovery +1 pp", recovery_pp=1),
    Shock("Correlation", "ρ USD/FX +0.01", corr_points=0.01),
)


@dataclass(frozen=True, eq=False)
class Impact:
    """All economic outputs except stressed_profile are changes from base, in USD."""

    name: str
    unit: str
    clean: float
    xva: Adjustments
    peak: float
    ead: float
    private: bool
    stressed_profile: Profile
    run_id: str
    valuation_id: str

    @property
    def adjusted(self) -> float:
        return self.clean + self.xva.total


def _bump(times: tuple[float, ...], bp: float, bucket: float | None) -> np.ndarray:
    if bucket is not None and bucket not in times:
        raise ValueError("Select an existing quote pillar.")
    return np.array([bp * 1e-4 if bucket is None or t == bucket else 0.0 for t in times])


def _usd(curve: OISCurve, shock: Shock) -> OISCurve:
    if not (shock.usd_bp or shock.twist_bp):
        return curve
    shift = _bump(curve.times, shock.usd_bp, shock.usd_bucket)
    twist = np.interp(curve.times, [1, 10], [-1.0, 1.0])
    return curve.bumped(shift + twist * shock.twist_bp * 1e-4)


def stressed_inputs(base: Result, shock: Shock) -> tuple[Market, Settings]:
    """Shock market-wide factors. Targeted shifts belong to the book in impact()."""
    if shock.client_name is not None and shock.cp_bucket is not None:
        raise ValueError("A client-specific credit shock uses a parallel CDS shift.")
    m, s = base.market, base.settings
    model = model_for(m, s)
    scale = 1 + shock.vol_pct / 100
    stressed = replace(
        m,
        usd=_usd(m.usd, shock),
        eur=m.eur.bumped(_bump(m.eur.times, shock.eur_bp, shock.eur_bucket))
        if shock.eur_bp
        else m.eur,
        spot=m.spot * (1 + shock.spot_pct / 100),
        cpty=m.cpty
        if shock.client_name is not None
        else m.cpty.bumped(_bump(m.cpty.times, shock.cp_bp, shock.cp_bucket)),
        bank=m.bank.bumped(_bump(m.bank.times, shock.bank_bp, shock.bank_bucket)),
        # 1 pp is 100 bp in the units of _bump.
        fx_atm=m.fx_atm.bumped(
            _bump(m.fx_atm.times, 100 * shock.fx_vol_pp, shock.fx_bucket), scale
        ),
    )
    return stressed, replace(
        s,
        # Rate sensitivities freeze the other fitted rate parameters. ATM FX quotes
        # keep their price because the spot volatility is bootstrapped again.
        fx_vol=None if s.fx_vol is None else s.fx_vol * scale + shock.fx_vol_pp / 100,
        sigma_usd=model.sigma_usd * scale + shock.usd_sigma_bp * 1e-4,
        sigma_eur=model.sigma_eur * scale + shock.eur_sigma_bp * 1e-4,
        rho_dx=s.rho_dx + shock.corr_points,
        funding=s.funding + shock.funding_bp * 1e-4,
        im_funding=s.im_funding + shock.im_bp * 1e-4,
    )


def impact(base: Result, shock: Shock) -> Impact:
    """Rebuild affected curves. Under independent credit, reuse discounted path means."""
    market, settings = stressed_inputs(base, shock)
    active = {item.counterparty for item in base.sets.values()}
    selected = active if shock.client_name is None else {shock.client_name}
    if not selected <= active:
        raise ValueError("Choose a counterparty with live trades for this credit shock.")
    basis = 0.0 if shock.client_name is None else shock.cp_bp
    terms = tuple(
        (
            name,
            replace(c, spread_bp=c.spread_bp + basis, recovery=c.recovery + shock.recovery_pp / 100)
            if name in selected
            else c,
        )
        for name, c in base.book.credits
    )
    book = replace(base.book, credits=terms)
    if shock.requires_paths:
        new = value(book, market, settings)
        if new.run_id != base.run_id:
            raise ValueError("Use the original portfolio run, outside a multi-book comparison.")
        clean, cost, profile, ead = new.clean, new.xva, new.profile, new.ead
    else:
        clean, profile, ead = base.clean, base.profile, base.ead
        cost = Adjustments()
        by_name = {
            name: weights(base.grid, *credit_curves(market, c, settings), settings)
            for name, c in terms
            if name in active
        }
        for item in base.sets.values():
            cost += item.basis.price(by_name[item.counterparty])
    return Impact(
        shock.name,
        shock.unit,
        clean - base.clean,
        cost - base.xva,
        profile.peak - base.profile.peak,
        ead - base.ead,
        market.private,
        profile,
        base.run_id,
        base.valuation_id,
    )


Progress = Callable[[int, int, str], None]


def evaluate(
    base: Result, shocks: tuple[Shock, ...], progress: Progress | None = None
) -> tuple[Impact, ...]:
    output = []
    for i, shock in enumerate(shocks):
        if progress:
            progress(i, len(shocks), shock.name)
        try:
            output.append(impact(base, shock))
        except ValueError as exc:
            raise ValueError(f"{shock.name} could not be applied. {exc}") from exc
    if progress:
        progress(len(shocks), len(shocks), "Complete")
    return tuple(output)


def stress_suite(base: Result, progress: Progress | None = None) -> tuple[Impact, ...]:
    return evaluate(base, STRESSES, progress)


def sensitivities(base: Result, progress: Progress | None = None) -> tuple[Impact, ...]:
    return evaluate(base, GREEKS, progress)


# Quote family, market strip, shock size, shock bucket, label and unit.
LADDERS = {
    "USD OIS": ("OIS_USD", "usd", "usd_bp", "usd_bucket", "USD", "OIS +1 bp"),
    "EUR OIS": ("OIS_EUR", "eur", "eur_bp", "eur_bucket", "EUR", "OIS +1 bp"),
    "Client CDS": ("CDS_CP", "cpty", "cp_bp", "cp_bucket", "Client", "CDS +1 bp"),
    "Bank CDS": ("CDS_BANK", "bank", "bank_bp", "bank_bucket", "Bank", "CDS +1 bp"),
    "FX vol": ("FX_VOL", "fx_atm", "fx_vol_pp", "fx_bucket", "FX", "ATM vol +1 pp"),
}


def bucket_shocks(market: Market, ladder: str) -> tuple[Shock, ...]:
    """Move one original quote at a time, then calibrate again."""
    if ladder not in LADDERS:
        raise ValueError("Choose one of the quoted strips.")
    family, strip, size, bucket, name, unit = LADDERS[ladder]
    labels = {q.time: q.tenor for q in market.quotes if q.family == family and q.value is not None}
    return tuple(
        replace(Shock(f"{name} {labels.get(t, f'{t:g}Y')}", unit), **{size: 1.0, bucket: t})
        for t in getattr(market, strip).times
    )
