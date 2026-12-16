"""Financial report pages for simulated exposure, adjustments, risk and supervisory EAD."""

from __future__ import annotations

from collections.abc import Sequence
from math import fsum

import numpy as np

from xva_core.deal import Deal
from xva_core.engine.results import COMPONENTS
from xva_core.risk import Impact

from .pdf_charts import Trace, bridge, impact_bars, line_chart
from .pdf_style import (
    BLUE,
    BODY_TEXT,
    INK,
    TEAL,
    Cell,
    Metric,
    Paper,
    life,
    number,
    pct,
    term,
    tone,
)

# The embedded faces cover Latin text. Translate symbols only in shock descriptions.
_UNITS = str.maketrans({"σ": "vol", "ρ": "corr.", "Δ": "Change ", "→": "to", "√": "sqrt"})


def _signed(v: float, digits: int = 0, *, emphasis: bool = False) -> Cell:
    return Cell(number(v, digits, signed=True), color=tone(v), bold=emphasis)


def exposure(p: Paper) -> None:
    r = p.r
    q = r.profile
    p.page(
        "Economic exposure",
        "Netting and collateral",
        "Gross exposure sums positive trade marks. The next two views apply legal offsets and then collateral.",
    )
    line_chart(
        p,
        "Potential future exposure at 95%",
        q.times,
        [
            Trace("Gross", r.gross.pfe95, INK, (2, 2)),
            Trace("Netted, unsecured", r.unsecured.pfe95, BLUE, (6, 3)),
            Trace("Current agreements", q.pfe95, TEAL),
        ],
        205,
        peak=2 if q.peak else None,
    )
    comparisons = [
        (
            label,
            number(v.average),
            number(v.peak),
            term(v.peak_time) if v.peak else "—",
            number(v.pfe99.max()),
            number(cva),
        )
        for label, v, cva in (
            ("Gross", r.gross, r.gross_cva),
            ("Netted, unsecured", r.unsecured, r.unsecured_cva),
            ("Current agreements", q, r.xva.cva),
        )
    ]
    p.table(
        "Effect of the agreements",
        [
            ("Treatment", 122),
            ("Avg EPE", 73),
            ("Peak 95%", 82),
            ("Peak date", 70),
            ("Peak 99%", 88),
            ("CVA", 75),
        ],
        comparisons,
        meta="USD   /   bank view",
    )
    # Use genuine nodes, including the actual observed 95% peak and final settlement.
    horizon = float(q.times[-1])
    intervals = int(horizon) if horizon.is_integer() and 4 <= horizon <= 7 else 6
    selected = {int(np.argmin(np.abs(q.times - t))) for t in np.linspace(0, horizon, intervals + 1)}
    selected.add(int(np.argmax(q.pfe95)))
    rows = [
        (
            term(q.times[i]),
            number(q.epe[i]),
            number(q.ee_se[i]),
            number(q.ene[i]),
            number(q.pfe95[i]),
            number(q.pfe99[i]),
            number(r.unsecured.pfe95[i]),
        )
        for i in sorted(selected)
    ]
    p.table(
        "Selected observation dates",
        [
            ("Tenor", 60),
            ("EPE", 72),
            ("EPE error", 63),
            ("ENE", 75),
            ("PFE 95%", 83),
            ("PFE 99%", 83),
            ("Unsec. 95%", 85),
        ],
        rows,
        meta="USD   /   after collateral unless marked",
        gap=10,
        reserve=53,
    )
    low, high = q.peak_interval
    p.note(
        "ENE is signed negative. EPE error is the standard error of the positive exposure mean. "
        "Average EPE uses one point per interval. PFE is a pointwise quantile. "
        f"The 95% sampling interval of the peak 95% PFE runs from {number(low)} to {number(high)}. "
        "At valuation, clean MTM is known "
        "but margined exposure can include simulated changes over the close-out period. "
        "Coincident curves indicate equal values."
    )


def adjustments(p: Paper) -> None:
    r = p.r
    p.page(
        "Bank economics",
        "Valuation adjustments",
        "Signed amounts reconcile clean MTM to the adjusted portfolio value. Negative entries reduce bank value.",
    )
    bridge(p)
    rows: list[tuple[str | Cell, ...]] = []
    for key, s in r.sets.items():
        rows.append(
            (
                key,
                number(s.capital.mtm),
                *(number(v) for v in s.xva.items().values()),
                _signed(s.xva.total),
            )
        )
    p.table(
        "Contribution by netting set",
        [
            ("Set", 73),
            ("Clean PV", 78),
            ("CVA", 63),
            ("DVA", 59),
            ("FVA", 59),
            ("MVA", 59),
            ("KVA", 64),
            ("Total xVA", 75),
        ],
        rows,
        meta="USD   /   signed",
    )
    p.table(
        "CVA reconciliation",
        [("Exposure treatment", 166), ("CVA", 112), ("Change", 95), ("Source of change", 146)],
        [
            ("Individual trades", number(r.gross_cva, 2), "—", "Base"),
            (
                "Netted, unsecured",
                number(r.unsecured_cva, 2),
                _signed(r.netting_benefit, 2),
                "Legal netting",
            ),
            (
                "Current agreements",
                number(r.xva.cva, 2),
                _signed(r.collateral_benefit, 2),
                "Collateral terms",
            ),
        ],
        meta="USD   /   gross to current",
        reserve=100,
    )
    p.require(100)
    p.heading("Monte Carlo uncertainty", "95% intervals   /   USD")
    for label, est in (("Total xVA", r.uncertainty), ("CVA", r.cva_uncertainty)):
        p.note(
            f"{label} ranges from {number(est.lower, 2)} to {number(est.upper, 2)}. "
            f"Estimated standard error {number(est.se, 2)}.",
            color=BODY_TEXT,
            gap=5,
        )
    p.note(
        f"Credit and debit adjustments sum to USD {number(r.xva.bilateral, 2, signed=True)}. "
        "Funding, margin and capital charges follow internal transfer-pricing assumptions."
    )


def deal_page(p: Paper, d: Deal) -> None:
    t = d.trade
    fair, unit = {
        "IRS": ("Fair fixed rate", "USD / coupon bp"),
        "SWPT": ("Fair premium", "USD / notional bp"),
        "FX": ("Fair outright", "USD / pip"),
    }[t.product]

    def quote(v: float) -> str:
        if t.product == "SWPT":
            return number(v * 1e4, 2) + " bp"
        return pct(v, 5) if t.product == "IRS" else number(v, 6)

    a = d.before.book.agreement(t.netting_set)
    csa = a.csa
    credit = dict(d.before.book.credits)[t.counterparty]
    schedule = life(t)
    if t.start and t.product == "IRS":
        schedule = f"{term(t.start)} to {term(t.maturity)}"
    if t.product != "FX":
        schedule += f" · {term(t.frequency)} coupons"
    strike = number(t.strike, 6) if t.product == "FX" else pct(t.strike, 5)
    body = (
        f"{t.id}   /   {t.counterparty} · {t.netting_set}   /   {t.product} · {t.side}   /   "
        f"{t.currency} {number(t.notional, 2)}   /   {schedule}   /   Strike {strike}"
    )
    p.page("Pre-trade analysis", "Incremental pricing", body)
    p.metrics(
        [
            Metric(
                "Incremental xVA", number(d.delta.total, 2, signed=True), color=tone(d.delta.total)
            ),
            Metric("Trade clean PV", number(d.clean, 2)),
            Metric("All-in trade PV", number(d.adjusted, 2)),
        ],
        hero=True,
    )
    p.metrics(
        [
            Metric(fair, quote(d.fair)),
            Metric("Indicative quote", quote(d.quote), color=TEAL),
            Metric("Quote shift", number(d.shift, 3, signed=True) + " " + d.unit),
            Metric(unit, number(d.pv01, 2)),
        ]
    )
    base, after, solo = d.before, d.after, d.standalone
    rows: list[tuple[str | Cell, ...]] = []
    for key in COMPONENTS:
        values = [r.xva.items()[key] for r in (solo, base, after)]
        rows.append((key, *(number(v, 2) for v in values), _signed(d.delta.items()[key], 2)))
    rows.extend(
        [
            (
                Cell("Total xVA", bold=True),
                number(solo.xva.total, 2),
                number(base.xva.total, 2),
                number(after.xva.total, 2),
                _signed(d.delta.total, 2, emphasis=True),
            ),
            (
                "Peak PFE 95%",
                number(solo.profile.peak),
                number(base.profile.peak),
                number(after.profile.peak),
                number(d.peak_change, signed=True),
            ),
            (
                "SA-CCR EAD",
                number(solo.ead),
                number(base.ead),
                number(after.ead),
                number(d.ead_change, signed=True),
            ),
        ]
    )
    p.table(
        "Impact of the ticket",
        [
            ("Measure", 99),
            ("Standalone", 105),
            ("Before", 105),
            ("After", 105),
            ("After − before", 105),
        ],
        rows,
        meta=f"USD   /   common grid {base.run_id}",
        leading=9.6,
        gap=13,
    )
    line_chart(
        p,
        "PFE before and after the trade",
        base.profile.times,
        [
            Trace("Before · PFE 95%", base.profile.pfe95, BLUE, (5, 3)),
            Trace("After · PFE 95%", after.profile.pfe95, TEAL),
        ],
        152,
    )
    margin = (
        (
            f"VM every {csa.frequency_days}d, {csa.mpor_days}d MPOR, threshold {number(csa.threshold)}, "
            f"MTA {number(csa.mta)}, IM {number(csa.im)}"
        )
        if csa.margined
        else "unsecured"
    )
    comparison = (
        "The common ticket grid or revised terms can change the before case versus the overview."
        if base.valuation_id != p.r.valuation_id
        else "The three cases use the same terms and scenarios."
    )
    p.note(
        f"Ticket terms   /   {margin}. CDS shift {number(credit.spread_bp, 2, signed=True)} bp, "
        f"recovery {pct(credit.recovery)}. {comparison}",
        gap=5,
    )
    p.note(
        f"Unsecured CVA netting benefit {number(d.netting_benefit, 2, signed=True)}. "
        f"Shared-set effect versus standalone xVA {number(d.benefit, 2, signed=True)}. "
        f"The 95% interval for incremental xVA is {number(d.uncertainty.lower, 2)} to {number(d.uncertainty.upper, 2)}.",
        gap=5,
    )
    p.note(
        "The indicative premium is the adjusted value of the option per unit of notional. The bank pays at most "
        "this amount or asks at least this amount. It settles today and leaves the exposure unchanged."
        if t.product == "SWPT"
        else "The indicative quote holds incremental xVA fixed at the ticket strike. Divide it by the positive USD "
        "value of one bp or pip, then reverse the shift for receiving fixed or selling EUR."
    )


def risk_page(p: Paper, cases: Sequence[Impact], *, sensitivities: bool) -> None:
    if sensitivities:
        p.page(
            "Bump and reprice",
            "Sensitivities",
            "One-sided changes for the stated bumps. Different shocks have different units.",
        )
    else:
        p.page(
            "Scenario analysis",
            "Stress testing",
            "Changes from the base portfolio using common random numbers, the same dates and the same path count.",
        )
    impact_bars(p, cases)
    rows: list[tuple[str | Cell, ...]] = []
    for item in cases:
        last = (item.xva.cva, item.xva.dva) if sensitivities else (item.peak, item.ead)
        rows.append(
            (
                Cell(item.name, item.unit.translate(_UNITS), bold=True),
                number(item.clean, 2, signed=True),
                _signed(item.xva.total, 2),
                _signed(item.adjusted, 2),
                *(number(v, 2, signed=True) for v in last),
            )
        )
    tail = ("CVA", "DVA") if sensitivities else ("Peak 95%", "EAD")
    p.table(
        "Changes by risk factor" if sensitivities else "Scenario impacts",
        [
            ("Risk / shock", 145),
            ("Clean PV", 78),
            ("Total xVA", 74),
            ("Adjusted PV", 83),
            (tail[0], 76),
            (tail[1], 73),
        ],
        rows,
        meta="USD   /   shocked less base",
        leading=9.7,
        size=7.9,
        gap=10,
        reserve=43,
    )
    p.note(
        "One basis point is 0.0001 in decimal rates. One percentage point (pp) is 0.01. Volatility "
        "shocks scale both rate volatilities and the ATM FX quotes. A CDS shock changes running spreads before hazard recalibration. "
        "Displayed values are changes, including the sign of each cost."
    )


def capital(p: Paper) -> None:
    r = p.r
    p.page(
        "Supervisory exposure",
        "Capital and SA-CCR",
        "Each legal agreement is calculated separately. Supervisory PFE comes from risk add-ons and a multiplier.",
    )
    sets = {key: s.capital for key, s in r.sets.items()}
    rc = fsum(a.rc for a in sets.values())
    pfe = fsum(a.pfe for a in sets.values())
    relief = fsum(a.uncapped_ead - a.ead for a in sets.values())
    p.metrics(
        [
            Metric("Replacement cost", number(rc)),
            Metric("Regulatory PFE", number(pfe)),
            Metric("Cap reduction", number(relief)),
            Metric("Final EAD", number(r.ead), color=TEAL),
        ]
    )
    p.table(
        "Netting sets",
        [
            ("Set", 78),
            ("MPOR", 44),
            ("Collateral", 72),
            ("RC", 65),
            ("Add-on", 71),
            ("Mult.", 45),
            ("PFE", 68),
            ("EAD", 76),
        ],
        [
            (
                key,
                f"{v.mpor_days}d" if v.margined else "—",
                number(v.collateral),
                number(v.rc),
                number(v.addon),
                number(v.multiplier, 4),
                number(v.pfe),
                number(v.ead) + ("*" if v.capped else ""),
            )
            for key, v in sets.items()
        ],
        meta="USD   /   alpha 1.4",
        leading=8.8,
        gap=10,
    )
    hedge_rows = []
    legs = []
    for key, v in sets.items():
        for h in v.hedging_sets:
            b = tuple(number(x) for x in h.buckets) if h.buckets else ("—", "—", "—")
            hedge_rows.append(
                (
                    key,
                    h.hedging_set,
                    *b,
                    number(h.effective_notional),
                    pct(h.supervisory_factor),
                    number(h.addon),
                )
            )
        for leg in v.legs:
            legs.append(
                (
                    leg.trade_id,
                    leg.hedging_set,
                    str(leg.bucket or "—"),
                    f"{leg.delta:+.4g}".replace("-", "−"),
                    number(leg.duration, 4) if leg.duration is not None else "—",
                    number(leg.adjusted_notional),
                    number(leg.maturity_factor, 4),
                    number(leg.effective_notional),
                )
            )
    p.table(
        "Hedging sets",
        [
            ("Set", 67),
            ("Risk", 53),
            ("< 1Y", 68),
            ("1Y–5Y", 78),
            ("> 5Y", 78),
            ("Effective", 82),
            ("Factor", 45),
            ("Add-on", 67),
        ],
        hedge_rows,
        left=2,
        meta="USD   /   signed IR bucket sums",
        leading=8.8,
        size=7.8,
        gap=10,
    )
    p.table(
        "Supervisory inputs by trade",
        [
            ("Trade", 79),
            ("Risk", 58),
            ("Bucket", 48),
            ("Delta", 44),
            ("Duration", 63),
            ("Adjusted N", 91),
            ("MF", 48),
            ("Effective N", 90),
        ],
        legs,
        left=2,
        meta="USD notionals   /   duration in years",
        leading=8.8,
        gap=10,
        reserve=60,
    )
    p.note(
        "Multiply adjusted notional by supervisory delta and maturity factor (MF) to obtain effective notional. "
        "Net within IR buckets before partial offsets across maturities. FX nets by currency pair. "
        "Collateral includes VM and eligible received IM.",
        gap=5,
    )
    cap_note = " Asterisks mark binding caps." if any(v.capped for v in sets.values()) else ""
    p.note(
        "EAD = 1.4 × (RC + regulatory PFE) − cap reduction. "
        "A margined set is capped at its unmargined EAD. Regulatory MPOR floors apply." + cap_note
    )
