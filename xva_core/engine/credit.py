"""Default weights and signed, bank-side transfer pricing on a common event grid."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import exprel

from xva_core.curves import CreditCurve, Market, bootstrap_cds
from xva_core.domain import Credit, Settings
from xva_core.pricing import Model, bootstrap_fx_vol

from .grid import Array, Grid


def model_for(market: Market, settings: Settings) -> Model:
    """Use calibrated dynamics unless an explicit model override was supplied.

    The spot volatility comes last. It absorbs the rate dynamics and correlations
    in force, so quoted ATM options keep their price when one of those moves.
    """
    s = settings
    model = Model(
        usd=market.usd,
        eur=market.eur,
        spot=market.spot,
        a_usd=market.usd_hw.a if s.a_usd is None else s.a_usd,
        a_eur=market.eur_hw.a if s.a_eur is None else s.a_eur,
        sigma_usd=market.usd_hw.sigma if s.sigma_usd is None else s.sigma_usd,
        sigma_eur=market.eur_hw.sigma if s.sigma_eur is None else s.sigma_eur,
        rho_de=s.rho_de,
        rho_dx=s.rho_dx,
        rho_ex=s.rho_ex,
    )
    if s.fx_vol is not None:
        return replace(model, fx_vol=s.fx_vol)
    atm = market.fx_atm
    return replace(model, fx_vol=bootstrap_fx_vol(model, zip(atm.times, atm.vols, strict=True)))


def credit_curves(
    market: Market, terms: Credit, settings: Settings
) -> tuple[CreditCurve, CreditCurve]:
    cp = market.cpty.bumped(terms.spread_bp * 1e-4)
    return (
        bootstrap_cds(cp.times, cp.spreads, terms.recovery, market.usd),
        bootstrap_cds(market.bank.times, market.bank.spreads, settings.bank_recovery, market.usd),
    )


@dataclass(frozen=True)
class Weights:
    cp_first: Array
    bank_first: Array
    joint_time: Array
    cva: Array
    dva: Array
    funding: Array
    im: Array
    capital: Array


def weights(grid: Grid, cp: CreditCurve, bank: CreditCurve, settings: Settings) -> Weights:
    """Integrate two competing independent hazards exactly between credit knots."""
    dt = np.diff(grid.nodes)
    hc = np.asarray(cp.hazards)[
        np.minimum(np.searchsorted(cp.times, grid.mid), len(cp.hazards) - 1)
    ]
    hb = np.asarray(bank.hazards)[
        np.minimum(np.searchsorted(bank.times, grid.mid), len(bank.hazards) - 1)
    ]
    joint = cp.survival(grid.nodes[:-1]) * bank.survival(grid.nodes[:-1])
    live = joint * dt * exprel(-(hc + hb) * dt)
    pc, pb = live * hc, live * hb
    return Weights(
        pc,
        pb,
        live,
        -pc * (1 - cp.recovery),
        pb * (1 - bank.recovery),
        -live * settings.funding,
        -live * settings.im_funding,
        -live * settings.capital_ratio * settings.hurdle,
    )
