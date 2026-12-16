"""Portfolio, name, set and trade exposures. CSA comparisons share a full event grid."""

from dataclasses import replace

import numpy as np
import streamlit as st

from xva_app import charts
from xva_app.controls import csa_editor, csa_name
from xva_app.design import (
    Metric,
    cell,
    horizon,
    money,
    note,
    palette,
    sections,
    stats,
    table,
    tenor,
    title,
    usd,
)
from xva_app.state import Workspace, update
from xva_core.diagnostics import trade_contribution
from xva_core.domain import CSA
from xva_core.engine.results import Profile
from xva_core.engine.valuation import run_many


def headline(p: Profile) -> None:
    stats(
        Metric(
            "Peak PFE 95%",
            usd(p.peak),
            f"At {horizon(p.peak_time)}" if p.peak else "Zero throughout",
            "accent",
        ),
        Metric("Peak PFE 99%", usd(float(p.pfe99.max())), "Empirical quantile"),
        Metric("Average EPE", usd(p.average), "Time-weighted"),
        Metric("Largest EPE", usd(float(p.epe.max())), "Pointwise mean"),
        Metric("Lowest ENE", usd(float(p.ene.min())), "Signed, bank side"),
        hero=True,
    )


def path_table(p: Profile) -> None:
    with st.expander("Exposure by observation date"):
        rows = [
            (
                f"{t:.5f}",
                usd(p.epe[i], full=True),
                usd(p.ene[i], full=True),
                usd(p.pfe95[i], full=True),
                usd(p.pfe99[i], full=True),
                usd(p.ee_se[i], full=True),
            )
            for i, t in enumerate(p.times)
        ]
        table(["Year", "EPE", "ENE", "PFE 95%", "PFE 99%", "EPE std error"], rows, height=325)


def portfolio_exposure(ws: Workspace) -> None:
    r = ws.result
    headline(r.profile)
    left, right = st.columns([1.66, 1])
    with left, st.container(key="panel-exposure", height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            title("Exposure over time")
            mode = st.segmented_control(
                "Overlay",
                ["95% CI", "No CSA", "Gross"],
                default="95% CI",
                label_visibility="collapsed",
                required=True,
                key="filter-overlay",
            )
        overlay = {"No CSA": r.unsecured, "Gross": r.gross}.get(mode)
        fig = charts.exposure(
            r.profile, overlay=overlay, comparison=str(mode), height=304, bands=mode == "95% CI"
        )
        charts.render(
            fig,
            "exposure-portfolio",
            "Portfolio exposure and pointwise risk measures over time.",
            private=ws.restricted,
        )
        low, high = r.profile.peak_interval
        note(
            "The bands are pointwise 95% sampling intervals. "
            f"With {ws.settings.paths:,} paths, the interval at the peak of the 95% PFE runs from {usd(low)} to {usd(high)}."
            if overlay is None
            else "The dashed line shows the alternative 95% quantile. The dotted line shows alternative expected positive exposure.",
            "rule",
        )
    with right, st.container(key="panel-offset", height="stretch"):
        title("Effect on CVA", tag="USD")
        fig = charts.bridge(
            r.gross_cva,
            {"Netting": r.netting_benefit, "Margin": r.collateral_benefit},
            "Gross",
            "Current",
            188,
        )
        charts.render(
            fig,
            "cva-effect",
            "Unsecured standalone CVA through netting and margin to the current signed CVA.",
            private=ws.restricted,
        )
        table(
            ["Scenario", "Avg EPE", "Peak 95%", "CVA"],
            [
                (n, usd(p.average), usd(p.peak), usd(cva))
                for n, p, cva in (
                    ("Gross", r.gross, r.gross_cva),
                    ("Netted", r.unsecured, r.unsecured_cva),
                    ("With CSA", r.profile, r.xva.cva),
                )
            ],
            total=True,
        )
        note(
            "Gross sums each positive trade mark. Netted allows offsets within each agreement. Margin also introduces the close-out period."
        )
    path_table(r.profile)


def drilldown(ws: Workspace) -> None:
    r = ws.result
    scope = st.segmented_control(
        "Group",
        ["Counterparty", "Netting set", "Trade"],
        default="Counterparty",
        required=True,
        label_visibility="collapsed",
        key="filter-drill",
    )
    p = palette()
    with st.container(key="panel-drill"):
        if scope == "Trade":
            with st.container(horizontal=True, vertical_alignment="center"):
                title(
                    "Standalone exposure",
                    "Positive and negative trade marks before any offset or collateral.",
                )
                code = st.selectbox(
                    "Trade ID", list(r.trades), width=210, label_visibility="collapsed"
                )
            value = r.trades[code]
            trade = next(t for t in r.book.trades if t.id == code)
            stats(
                Metric("Clean PV", usd(value.clean, full=True), trade.counterparty),
                Metric("Solo CVA", usd(value.standalone_cva, full=True), trade.netting_set),
                Metric("Average EPE", usd(value.average), "Portfolio horizon"),
                Metric("Maturity", tenor(trade.maturity), trade.currency + " · " + trade.side),
            )
            if code not in ws.contributions and st.button(
                "Calculate trade PFE and marginal risk",
                key="trade-contribution",
                icon=":material/functions:",
            ):
                try:
                    with st.spinner("Repricing the portfolio with and without this trade…"):
                        ws.contributions[code] = trade_contribution(r, code)
                except (ValueError, ArithmeticError) as exc:
                    note(str(exc), "warn")
            detail = ws.contributions.get(code)
            fig = (
                charts.exposure(detail.solo, height=280, bands=True)
                if detail
                else charts.compare(
                    r.profile.times,
                    [("EPE", value.epe, p.teal), ("ENE", value.ene, p.bad)],
                    height=280,
                    signed_axis=True,
                    area=True,
                )
            )
            charts.render(
                fig,
                "solo",
                "Unsecured standalone exposure for this trade.",
                private=ws.restricted,
            )
            if detail:
                title(
                    "Marginal contribution",
                    "Full portfolio less the portfolio without this trade, including current CSA terms.",
                    tag="Same paths",
                )
                stats(
                    Metric(
                        "Marginal xVA",
                        usd(detail.xva.total, signed=True, full=True),
                        f"Paired SE {usd(detail.uncertainty.se, full=True)}",
                    ),
                    Metric(
                        "Marginal CVA",
                        usd(detail.xva.cva, signed=True, full=True),
                        "Signed bank value",
                    ),
                    Metric("Δ peak PFE 95%", usd(detail.peak, signed=True), "Portfolio peak"),
                    Metric("Δ SA-CCR EAD", usd(detail.ead, signed=True), "After set caps"),
                )
                note(
                    "A negative peak change means this position reduces portfolio tail risk. Marginal contributions overlap and need not sum to the book total."
                )
                path_table(detail.solo)
            else:
                note(
                    "Solo CVA excludes other positions and margin. Calculate marginal risk to see the effect of this trade inside the portfolio."
                )
            return
        profiles = r.names if scope == "Counterparty" else {a: s.profile for a, s in r.sets.items()}
        with st.container(horizontal=True, vertical_alignment="center"):
            title(
                str(scope) + " exposure",
                "Positive and negative exposure are aggregated separately by legal agreement.",
            )
            key = st.selectbox(
                str(scope),
                list(profiles),
                width=230,
                label_visibility="collapsed",
                key="explore-" + str(scope),
            )
        profile = profiles[key]
        headline(profile)
        charts.render(
            charts.exposure(profile, height=270, bands=True),
            "entity-exposure",
            "Mean and tail exposure for the selected risk group.",
            private=ws.restricted,
        )
        rows = [
            (
                cell(k, "accent" if k == key else ""),
                usd(x.average),
                usd(x.peak),
                usd(float(x.pfe99.max())),
                horizon(x.peak_time) if x.peak else "—",
            )
            for k, x in profiles.items()
        ]
        table(
            [str(scope), "Avg EPE", "Peak PFE 95%", "Peak PFE 99%", "95% peak date"],
            rows,
            height=254,
        )
    path_table(profile)


def margin(ws: Workspace) -> None:
    r = ws.result
    p = palette()
    with st.container(key="panel-balances"):
        with st.container(horizontal=True, vertical_alignment="center"):
            title(
                "Collateral balances",
                "Expected posted VM is shown below zero. IM is the segregated amount on each side.",
            )
            key = st.selectbox(
                "Balances", ["All sets", *r.sets], width=190, label_visibility="collapsed"
            )
        selected = [s for name, s in r.sets.items() if key in ("All sets", name)]
        held, posted, initial = (
            np.sum([getattr(s, field) for s in selected], axis=0)
            for field in ("vm_held", "vm_posted", "im")
        )
        stats(
            Metric("Opening VM", usd(held[0] - posted[0], signed=True), "Net cash to bank"),
            Metric("Peak mean held", usd(held.max()), "Received VM"),
            Metric("Peak mean posted", usd(posted.max()), "Posted VM"),
            Metric("Opening IM", usd(initial[0]), "Per side"),
        )
        fig = charts.compare(
            r.profile.times,
            [
                ("Held VM", held, p.teal),
                ("Posted VM", -posted, p.bad),
                ("IM per side", initial, p.gold),
            ],
            height=285,
            signed_axis=True,
            area=True,
        )
        charts.render(
            fig,
            "vm-balances",
            "Mean held and posted variation margin and segregated initial margin.",
            private=ws.restricted,
        )
        rows = [
            (
                a.name,
                a.counterparty,
                csa_name(a.csa),
                usd(a.csa.threshold),
                usd(a.csa.mta),
                money(r.sets[a.name].xva.cva - r.sets[a.name].unsecured_cva),
                money(r.sets[a.name].xva.mva),
            )
            for a in r.book.active
            if key in ("All sets", a.name)
        ]
        table(
            ["Set", "Counterparty", "Terms", "Threshold", "MTA", "CVA benefit", "MVA"],
            rows,
            left=(0, 1, 2),
            height=270,
        )
        note(
            "VM earns the simulated USD overnight rate between calls. Settled margin stays frozen in discounted units "
            "through close-out. The defaulter’s posted IM may absorb a loss."
        )


def collateral_lab(ws: Workspace) -> None:
    book = ws.book
    left, right = st.columns([1, 1.94])
    with left, st.container(key="panel-csa-lab"):
        title("Proposed terms", tag="USD")
        key = st.selectbox("Change netting set", [a.name for a in book.active], key="trial-set")
        a = book.agreement(key)
        note(a.counterparty + " · " + csa_name(a.csa))
        options = ["Daily VM", "Weekly VM", "Unsecured", "Current terms"]
        style = st.selectbox("Starting point", options, key="trial-kind")
        default = {
            "Daily VM": CSA(True),
            "Weekly VM": CSA(True, frequency_days=5),
            "Unsecured": CSA(),
            "Current terms": a.csa,
        }[style]
        terms = csa_editor(default, f"trial-{ws.revision}-{key}-{style}")
        alt = book.with_terms(replace(a, csa=terms), dict(book.credits)[a.counterparty])
        if st.button("Compare agreements", type="primary", width="stretch", key="trial-run"):
            try:
                with st.spinner("Repricing both agreements on one event grid…"):
                    ws.comparison = run_many((book, alt), ws.market, ws.settings)
            except ValueError as exc:
                note(str(exc), "warn")
    with right, st.container(key="panel-csa-effect"):
        p = palette()
        if not ws.comparison or ws.comparison[1].book != alt:
            title("Current agreement", f"{key} · {csa_name(a.csa)}")
            s = ws.result.sets[key]
            stats(
                Metric("CVA", usd(s.xva.cva, full=True)),
                Metric("Peak PFE 95%", usd(s.profile.peak)),
                Metric("EAD", usd(s.capital.ead)),
            )
            fig = charts.exposure(s.profile, height=260)
            charts.render(
                fig,
                "csa-current",
                "Current agreement exposure and tail quantiles.",
                private=ws.restricted,
            )
            note(
                "The proposal has no effect on the book until it is applied. Compare to see both agreements on the same simulated paths.",
                "rule",
            )
            return
        base, after = ws.comparison
        start, end = base.sets[key], after.sets[key]
        title(
            "Agreement comparison",
            key + " · " + csa_name(a.csa) + " → " + csa_name(terms),
            tag="Same paths",
        )
        fig = charts.compare(
            start.profile.times,
            [
                ("Proposed PFE 95%", end.profile.pfe95, p.teal),
                ("Current PFE 95%", start.profile.pfe95, p.soft),
            ],
            height=218,
            area=True,
        )
        charts.render(
            fig,
            "csa-comparison",
            "Alternative and current agreement tail exposures under the same shocks.",
            private=ws.restricted,
        )
        metrics = [
            ("Average EPE", start.profile.average, end.profile.average),
            ("Peak PFE 95%", start.profile.peak, end.profile.peak),
            ("CVA", start.xva.cva, end.xva.cva),
            ("FVA", start.xva.fva, end.xva.fva),
            ("MVA", start.xva.mva, end.xva.mva),
            ("SA-CCR EAD", start.capital.ead, end.capital.ead),
            ("Total xVA", start.xva.total, end.xva.total),
        ]
        table(
            ["Measure", "Current", "Proposed", "Change"],
            [
                (n, usd(x, full=True), usd(y, full=True), cell(usd(y - x, full=True, signed=True)))
                for n, x, y in metrics
            ],
            total=True,
        )
        note(
            f"Portfolio xVA change {usd(after.xva.total - base.xva.total, full=True, signed=True)}. "
            "Applying the terms can change the grid and the Monte Carlo sample."
        )
        if st.button("Apply proposal to book", disabled=alt == book):
            update(ws, book=alt, message=f"New collateral terms applied to {key}")


def exposures(ws: Workspace) -> None:
    views = {
        "Profile": portfolio_exposure,
        "By entity": drilldown,
        "Balances": margin,
        "Compare CSAs": collateral_lab,
    }
    selected = sections(
        "Exposure", "Future replacement risk under netting and margin.", list(views), "exposure"
    )
    views[selected](ws)
