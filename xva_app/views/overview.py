"""Portfolio economics and an immediately actionable pre-trade comparison."""

from html import escape

import streamlit as st

from xva_app import charts
from xva_app.design import (
    Metric,
    bar,
    horizon,
    money,
    note,
    signed,
    stats,
    table,
    tenor,
    title,
    usd,
)
from xva_app.state import Workspace, get_deal, navigate
from xva_core.engine.results import Result


def counterparty_table(r: Result) -> None:
    rows = []
    for name, p in r.names.items():
        trades = [t for t in r.book.trades if t.counterparty == name]
        cva = sum(s.xva.cva for s in r.sets.values() if s.counterparty == name)
        share = cva / r.xva.cva if r.xva.cva else 0
        rows.append(
            (
                name,
                len(trades),
                usd(p.average),
                money(cva),
                bar(share) if r.xva.cva else "n.a.",
                share,
            )
        )
    rows.sort(key=lambda x: x[-1], reverse=True)
    table(
        ["Counterparty", "Trades", "Avg EPE", "CVA", "CVA share"],
        [row[:-1] for row in rows],
        height=240,
    )


def overview(ws: Workspace) -> None:
    r = ws.result
    p = r.profile
    stats(
        Metric(
            "Total xVA",
            usd(r.xva.total, full=True, signed=True),
            f"CVA  {usd(r.xva.cva, full=True)}",
            signed(r.xva.total),
        ),
        Metric("Clean MTM", usd(r.clean, full=True), f"{usd(r.notional)} notional"),
        Metric("Adjusted value", usd(r.adjusted, full=True), "Clean MTM + xVA"),
        Metric(
            "Peak PFE 95%",
            usd(p.peak),
            f"At {horizon(p.peak_time)}" if p.peak else "No positive peak",
        ),
        Metric("Average EPE", usd(p.average), "Time-weighted"),
        Metric(
            "SA-CCR EAD",
            usd(r.ead),
            f"{len(r.sets)} netting {'sets' if len(r.sets) != 1 else 'set'}",
        ),
        hero=True,
    )
    left, right = st.columns([1.66, 1])
    with left, st.container(key="panel-overview-profile", gap="small"):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            title("Exposure profile")
            mode = st.segmented_control(
                "Margin view",
                ["Current CSA", "No CSA", "Compare"],
                default="Current CSA",
                label_visibility="collapsed",
                required=True,
                key="filter-exposure",
            )
        active = p if mode != "No CSA" else r.unsecured
        offset = not (active.epe.any() or active.ene.any()) and r.gross.peak > 0
        if offset and mode != "Compare":
            fig = charts.exposure(active, overlay=r.gross, comparison="Gross")
            note("The net exposure is zero. The dashed curve shows risk before netting.")
        else:
            fig = charts.exposure(active, overlay=r.unsecured if mode == "Compare" else None)
        charts.render(
            fig,
            "future-exposure",
            "Expected positive and negative exposures and positive exposure quantiles over the remaining life.",
            private=ws.restricted,
        )
        st.html(
            f'<div class="x-insights"><span><b>{usd(r.netting_benefit, signed=True)}</b> Netting effect on CVA</span>'
            f"<span><b>{usd(r.collateral_benefit, signed=True)}</b> Margin effect on CVA</span></div>"
        )
    with right, st.container(key="panel-overview-bridge", gap="small"):
        title("Valuation bridge", tag="USD")
        charts.render(
            charts.waterfall(r, height=279),
            "valuation-bridge",
            "Signed adjustments from clean portfolio value to adjusted portfolio value.",
            private=ws.restricted,
        )
        st.html(
            f'<div class="x-insights"><span><b>{usd(r.uncertainty.se, full=True)}</b> MC standard error on total xVA</span></div>'
        )
    left, right = st.columns([1.66, 1])
    with left, st.container(key="panel-counterparties", height="stretch"):
        title("Counterparty exposure", tag="By CVA")
        counterparty_table(r)
    with right, st.container(key="panel-preview", gap="small", height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            title("Incremental xVA")
            st.button(
                "Price a deal",
                icon=":material/arrow_forward:",
                icon_position="right",
                key="open-deal",
                on_click=navigate,
                args=("Deal pricing",),
            )
        if ws.ticket_error:
            note("The proposed deal needs attention. Open the ticket to correct it.", "warn")
            return
        try:
            d = get_deal(ws)
        except (ValueError, ArithmeticError) as exc:
            note(str(exc), "warn")
            return
        t = d.trade
        label = f"{tenor(t.maturity)} {t.currency} {t.side.lower()} · {t.notional / 1e6:g}M"
        st.html(
            f'<div class="x-deal"><b>{escape(label)}</b><span>{escape(t.counterparty)}</span></div>'
        )
        stats(
            Metric(
                "Standalone",
                usd(d.standalone.xva.total, full=True, signed=True),
                "",
                signed(d.standalone.xva.total),
            ),
            Metric(
                "Incremental", usd(d.delta.total, full=True, signed=True), "", signed(d.delta.total)
            ),
        )
        if d.before.book != ws.book or d.before.run_id != ws.result.run_id:
            note("The proposal reprices both books on its own dates and terms.", "warn")
        direction = "reduces" if d.peak_change < 0 else "raises"
        if abs(d.peak_change) > 0.5:
            note(
                f"This ticket {direction} peak PFE by {usd(abs(d.peak_change))} on the same paths.",
                "rule",
            )
        else:
            note(
                "The ticket leaves the simulated peak PFE unchanged to the nearest dollar.", "rule"
            )
