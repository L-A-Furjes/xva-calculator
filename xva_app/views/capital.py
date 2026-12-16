"""Trace Basel CRE52 for the supported bilateral trade and collateral perimeter."""

from math import fsum

import streamlit as st

from xva_app import charts
from xva_app.controls import csa_name
from xva_app.design import Metric, bar, cell, fmt, note, pct, sections, stats, table, title, usd
from xva_app.state import Workspace
from xva_core.capital import CapitalResult

BASEL = "https://www.bis.org/committees/bcbs/basel-framework/standard/cre/52/inforce/2023-01-01/published/2020-06-05"


def overview_capital(ws: Workspace) -> None:
    r = ws.result
    items = [s.capital for s in r.sets.values()]
    rc = fsum(c.rc for c in items)
    pfe = fsum(c.pfe for c in items)
    cap = fsum(c.ead - c.uncapped_ead for c in items)
    c = ws.settings
    stats(
        Metric("SA-CCR EAD", usd(r.ead, full=True), "After set-level caps", "accent"),
        Metric("Replacement cost", usd(rc), "Sum across sets"),
        Metric("Regulatory PFE", usd(pfe), "Multiplier × add-on"),
        Metric("Capital proxy", usd(r.ead * c.capital_ratio), pct(c.capital_ratio, 1) + " of EAD"),
        Metric("KVA", usd(r.xva.kva, full=True), pct(c.hurdle, 1) + " hurdle"),
        hero=True,
    )
    left, right = st.columns([1.37, 1])
    with left, st.container(key="panel-ead-bridge", height="stretch"):
        title("From replacement cost to EAD", tag="USD")
        steps = {
            "Reg. PFE": pfe,
            "Alpha uplift": (CapitalResult.alpha - 1) * (rc + pfe),
            "Set caps": cap,
        }
        f = charts.bridge(rc, steps, "RC", "EAD", 236)
        charts.render(
            f,
            "capital-bridge",
            "Aggregate replacement cost plus regulatory PFE, alpha uplift and binding caps.",
            private=ws.restricted,
        )
        note(
            "Alpha is 1.4. The cap compares each margined set with its own unmargined treatment. "
            "Only final EADs are summed across agreements.",
            "rule",
        )
    with right, st.container(key="panel-ead-shares", height="stretch"):
        title("EAD by netting set", tag="After caps")
        rows = [
            (
                cell(n, "", v.counterparty),
                usd(v.capital.ead),
                bar(v.capital.ead / r.ead) if r.ead else "—",
            )
            for n, v in sorted(r.sets.items(), key=lambda x: -x[1].capital.ead)
        ]
        table(["Set / name", "EAD", "Share"], rows, height=233)
        note(
            "Regulatory PFE follows supervisory rules. The 95% exposure quantile is reported separately in Exposure.",
            "rule",
        )
    with st.container(key="panel-ead-aggregate"):
        title("Regulatory calculation", tag="CRE52")
        regulatory = []
        for n, s in r.sets.items():
            a = s.capital
            regulatory.append(
                (
                    n,
                    f"{a.mpor_days}d" if a.margined else "Unmargined",
                    *[usd(v, full=True) for v in (a.rc, a.addon)],
                    f"{a.multiplier:.5f}",
                    usd(a.pfe, full=True),
                    usd(a.uncapped_ead, full=True),
                    cell("Binding", "accent") if a.capped else "—",
                    cell(usd(a.ead, full=True), "accent"),
                )
            )
        table(
            [
                "Set",
                "Reg. MPOR",
                "RC",
                "Add-on",
                "Multiplier",
                "Reg. PFE",
                "Pre-cap EAD",
                "Cap",
                "EAD",
            ],
            regulatory,
            left=(0, 1),
            height=322,
        )
        note(
            "This bilateral subset assumes enforceable netting and eligible USD cash. The capital proxy is a desk assumption. "
            "Regulatory risk weights, CVA capital and bank-specific rules are outside scope."
        )


def detail(ws: Workspace) -> None:
    r = ws.result
    with st.container(horizontal=True, vertical_alignment="center"):
        title(
            "Set calculation", "Inspect the agreement, risk offsets and individual trade factors."
        )
        key = st.selectbox(
            "Netting set",
            list(r.sets),
            format_func=lambda n: n + " · " + r.sets[n].counterparty,
            width=263,
            label_visibility="collapsed",
        )
    c = r.sets[key].capital
    csa = ws.book.agreement(key).csa
    stats(
        Metric("Final EAD", usd(c.ead, full=True), "Capped" if c.capped else "Uncapped", "accent"),
        Metric("Clean mark", usd(c.mtm, full=True), csa_name(csa)),
        Metric("VM received", usd(c.vm, full=True, signed=True), "Negative when posted"),
        Metric("NICA", usd(c.nica, full=True), "Received IM"),
        Metric("Net mark", usd(c.mtm - c.collateral, full=True), "V − VM − NICA"),
    )
    left, right = st.columns([1.55, 1])
    with left, st.container(key="panel-hedges", height="stretch"):
        title("Hedging sets", "Net effective notionals are signed within each maturity bucket.")
        rows = []
        for g in c.hedging_sets:
            b = [usd(x, signed=True) for x in g.buckets] if g.buckets else ["—"] * 3
            rows.append(
                (
                    g.hedging_set,
                    *b,
                    usd(g.effective_notional),
                    pct(g.supervisory_factor, 1),
                    usd(g.addon, full=True),
                )
            )
        table(["Group", "<1Y", "1–5Y", ">5Y", "Effective", "SF", "Add-on"], rows)
        note(
            "Swaps and swaptions offset within each currency through the prescribed three-bucket formula. "
            "EUR/USD forwards share one FX set. Each group’s absolute risk amount contributes to the total.",
            "rule",
        )
        note(
            "The supervisory factor is 0.5% for rates and 4% for FX. A positive delta gains from higher rates or a stronger EUR."
        )
    with right, st.container(key="panel-cap-check", height="stretch"):
        title("Cap check")
        cases = [c, c.unmargined] if c.unmargined else [c]
        labels = ["Measure", "Applied inputs"] + (["Unmargined"] if c.unmargined else [])
        table(
            labels,
            [
                (name, *[usd(getattr(x, attr), full=True) for x in cases])
                for name, attr in [
                    ("RC", "rc"),
                    ("Add-on", "addon"),
                    ("PFE", "pfe"),
                    ("Pre-cap EAD", "uncapped_ead"),
                ]
            ],
            total=True,
        )
        if c.margined:
            note(
                f"Threshold {usd(csa.threshold)} · MTA {usd(csa.mta)} · RC floor {usd(max(csa.threshold + csa.mta - c.nica, 0))}. "
                f"Close-out lag {csa.mpor_days}d · regulatory MPOR {c.mpor_days}d. "
                "The comparison removes VM and retains received independent collateral."
            )
        else:
            note("No margin agreement. The maturity factor uses 10 business days to one year.")
    with st.container(key="panel-cap-legs"):
        title("Trade-level factors", tag="USD")
        rows = [
            (
                t.trade_id,
                t.hedging_set,
                fmt(t.delta, "+.4g"),
                usd(t.notional_usd),
                f"{t.duration:.5f}" if t.duration else "—",
                usd(t.adjusted_notional),
                f"{t.maturity_factor:.5f}",
                usd(t.effective_notional, signed=True),
                pct(t.supervisory_factor, 1),
            )
            for t in c.legs
        ]
        table(
            ["Trade", "Group", "δ", "Notional", "SD (Y)", "Adjusted", "MF", "Effective", "SF"],
            rows,
            left=(0, 1),
            height=355,
        )
        note(
            "SD is supervisory duration. The maturity factor MF scales adjusted notional. "
            "Effective notional equals δ × adjusted notional × MF. A swaption’s δ is a Black delta at the prescribed 50% volatility."
        )


def rules(ws: Workspace) -> None:
    with st.container(key="panel-cap-rules"):
        title("Bilateral swaps, swaptions and EUR/USD forwards", tag="CRE52")
        note(
            "EAD uses current clean marks and settled cash collateral. The bank’s segregated posted IM is assumed bankruptcy remote. "
            "Received IM is the net independent collateral amount. Use Cᵤ = NICA in the cap comparison and Cₘ = VM + NICA with margin."
        )
        st.latex(
            r"\begin{aligned}F&=TH+MTA-NICA\\"
            r"RC_u&=\max(V-C_u,0)\\"
            r"RC_m&=\max(V-C_m,F,0)\end{aligned}"
        )
        note(
            "A is the sum of rates and FX add-ons. With a zero add-on the PFE is zero, including when a multiplier would be undefined."
        )
        st.latex(r"m=\min\left(1,\,0.05+0.95\,\exp\left[\frac{V-C}{1.90 A}\right]\right)")
        st.latex(
            r"\begin{aligned}EAD_u&=1.4(RC_u+m_u A_u)\\"
            r"EAD^*_m&=1.4(RC_m+m_m A_m)\\"
            r"EAD_m&=\min(EAD^*_m,EAD_u)\end{aligned}"
        )
        title("Horizon and add-on")
        note(
            "Use 250 business days per year. The unmargined factor is the square root of remaining maturity floored at 10 days and capped at one year. "
            "For a bilateral CSA, use 1.5 times the square root of MPOR in years. For a call interval of f business days the supervisory floor is 9 + f, with an additional 20-day minimum above 5,000 trades. "
            "For this calculation we add f − 1 days to the post-default close-out lag before applying the floor."
        )
        st.latex(r"SD=\max\left(\frac{10}{250},\,\frac{e^{-0.05S}-e^{-0.05E}}{0.05}\right)")
        note(
            "Apply supervisory duration to the swap notional in USD, with S the start of the swap. Multiply by signed delta and maturity factor, then sum into buckets D₁, D₂, D₃ within each rate currency."
        )
        st.latex(
            r"\begin{aligned}B&=D_1^2+D_2^2+D_3^2\\"
            r"J&=1.4D_2(D_1+D_3)+0.6D_1D_3\\"
            r"A_{IR,c}&=0.005\sqrt{B+J}\end{aligned}"
        )
        note(
            "FX uses the EUR principal converted at spot. The add-on is 4% of the absolute net effective notional. "
            "The calculation excludes an incurred accounting CVA write-down, unilateral CSAs, disputes, illiquid collateral and local overlays."
        )
        title("Swaption delta")
        note(
            "A swap or a forward has a delta of one in absolute value. For a swaption expiring at T, use Black’s formula with the forward swap rate F, "
            "the strike K and a volatility of 50%, whatever the market says. Here ω is 1 for a payer and −1 for a receiver, and s is 1 for a bought option and −1 for a sold one."
        )
        st.latex(
            r"\delta=s\,\omega\,\Phi\!\left(\omega\,\frac{\ln\frac{F+\lambda}{K+\lambda}+\frac12\,0.5^2\,T}{0.5\sqrt{T}}\right)"
        )
        note(
            "The shift λ is zero unless a forward or a strike falls below 0.10%. It then lifts the lowest one to that level, with a single value per currency. "
            "Basel prescribes the shift in CRE52.40 and the EU sets the 0.10% in Regulation 2021/931."
        )
        st.link_button("Read Basel CRE52", BASEL, icon=":material/open_in_new:")


def capital(ws: Workspace) -> None:
    pages = {"EAD summary": overview_capital, "Set details": detail, "Rules": rules}
    view = sections(
        "Capital & SA-CCR",
        "Standardised exposure for bilateral rates and FX.",
        list(pages),
        "capital",
    )
    pages[view](ws)
