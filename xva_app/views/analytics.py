"""Signed adjustments, contribution timing, sampling uncertainty and wrong-way risk."""

import numpy as np
import streamlit as st

from xva_app import charts
from xva_app.design import (
    Metric,
    amount_change,
    fmt,
    money,
    note,
    palette,
    sections,
    signed,
    stats,
    table,
    title,
    usd,
)
from xva_app.state import Workspace
from xva_core.diagnostics import convergence, wrong_way
from xva_core.engine.results import COMPONENTS


def components(ws: Workspace) -> None:
    r = ws.result
    internal = r.xva.total - r.xva.bilateral
    stats(
        Metric(
            "Total xVA",
            usd(r.xva.total, signed=True, full=True),
            "Bank perspective",
            signed(r.xva.total),
        ),
        Metric("Credit value", usd(r.xva.bilateral, signed=True, full=True), "CVA + DVA"),
        Metric("Internal costs", usd(internal, signed=True, full=True), "FVA + MVA + KVA"),
        Metric("Adjusted value", usd(r.adjusted, full=True), "Clean MTM + total xVA"),
        hero=True,
    )
    left, right = st.columns([1.37, 1])
    with left, st.container(key="panel-cost-timing", height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            title("Present value by horizon")
            mode = st.segmented_control(
                "Timing",
                ["Cumulative", "Annual"],
                default="Cumulative",
                key="filter-timing",
                required=True,
                label_visibility="collapsed",
            )
        p = palette()
        amounts = np.sum([s.contributions for s in r.sets.values()], axis=0)
        if mode == "Cumulative":
            series = [
                (name, np.r_[0.0, np.cumsum(a)], color)
                for name, a, color in zip(
                    COMPONENTS, amounts, [p.bad, p.good, p.blue, p.gold, p.soft], strict=True
                )
            ]
            series.insert(0, ("Total", np.r_[0.0, np.cumsum(amounts.sum(axis=0))], p.teal))
            f = charts.compare(r.grid.nodes, series, height=255, signed_axis=True)
        else:
            f = charts.figure(height=255, years=False)
            last = int(np.ceil(r.grid.nodes[-1]))
            years = np.arange(1, last + 1)
            for name, a, color in zip(
                COMPONENTS, amounts, [p.bad, p.good, p.blue, p.gold, p.soft], strict=True
            ):
                annual = np.bincount(np.floor(r.grid.mid).astype(int), weights=a, minlength=last)
                f.add_bar(
                    x=years,
                    y=annual,
                    name=name,
                    marker_color=color,
                    hovertemplate=name + "  %{y:$,.0f}<extra></extra>",
                )
            f.update_layout(barmode="relative")
            f.update_xaxes(
                tickmode="array", tickvals=years, ticktext=[f"Y{year}" for year in years], nticks=10
            )
            charts.money_axis(f)
            f.update_yaxes(zeroline=True, zerolinecolor=p.line)
        charts.render(
            f,
            "cost-timing",
            "Discounted contributions to the five adjustments over the life of the book.",
            private=ws.restricted,
        )
        note(
            "Cash flows are shown at present value. Each interval contributes once at its midpoint. "
            "KVA uses a declining EAD proxy.",
            "rule",
        )
    with right, st.container(key="panel-cost-items", height="stretch"):
        title("Signed adjustments", tag="USD")
        rows = [
            (k, v, money(x))
            for (k, x), v in zip(
                r.xva.items().items(),
                [
                    "Counterparty default",
                    "Own default",
                    "Unsecured liquidity",
                    "Posted IM funding",
                    "Capital charge",
                ],
                strict=True,
            )
        ]
        rows.append(("Total", "Value effect", money(r.xva.total)))
        table(["Item", "Driver", "Adjustment"], rows, left=(0, 1), total=True)
        note(
            "DVA is the bank’s first-to-default benefit. The funding spread excludes a second own-credit charge."
        )
    with st.container(key="panel-cost-attribution"):
        title("Attribution by agreement", tag="Signed USD")
        totals = [
            (
                a,
                s.counterparty,
                *[usd(v, full=True) for v in s.xva.items().values()],
                money(s.xva.total),
            )
            for a, s in r.sets.items()
        ]
        totals.append(
            ("Total", "", *[usd(v, full=True) for v in r.xva.items().values()], money(r.xva.total))
        )
        table(
            ["Set", "Counterparty", *COMPONENTS, "Total xVA"],
            totals,
            left=(0, 1),
            height=352,
            total=True,
        )
        note(
            "Components are summed at full precision. Display rounding can move the total by a dollar."
        )


def credit_stress(ws: Workspace) -> None:
    r = ws.result
    left, right = st.columns([1, 1.86])
    with left, st.container(key="panel-wwr-setup"):
        title("Wrong-way risk", tag="CVA only")
        note(
            "Tilt each name’s default intensity with its current positive unsecured mark after settled VM and received IM."
        )
        beta = st.number_input("Loading β", -2.0, 2.0, 0.6, step=0.1, key="wwr-beta")
        note(
            "Positive β puts more default weight on high-exposure paths. Zero recovers independence. "
            "The driver uses information available before the margin period."
        )
        if st.button("Run dependence stress", type="primary", width="stretch"):
            try:
                with st.spinner("Matching survival on every interval…"):
                    ws.wwr = wrong_way(r, beta)
            except ValueError as exc:
                note(str(exc), "warn")
        note(
            "Conditional hazard levels are fitted to preserve each name’s marginal survival. "
            "The stochastic-rate CDS legs are not refitted. This experiment leaves the book and its price unchanged.",
            "rule",
        )
    with right, st.container(key="panel-wwr"):
        if ws.wwr is None or ws.wwr.beta != beta:
            title("Independent default", "Run the proposed loading to measure its CVA effect.")
            rows = [
                (
                    n,
                    usd(p.average),
                    usd(sum(s.xva.cva for s in r.sets.values() if s.counterparty == n), full=True),
                )
                for n, p in r.names.items()
            ]
            table(["Name", "Average EPE", "Base CVA"], rows)
        else:
            result = ws.wwr
            delta = result.stressed - result.base
            stats(
                Metric(
                    "CVA change",
                    usd(delta, signed=True, full=True),
                    f"β {fmt(result.beta, '+.2f')}",
                    signed(delta),
                ),
                Metric("Independent", usd(result.base, full=True), "Base CVA"),
                Metric("Conditional", usd(result.stressed, full=True), "Stressed CVA"),
            )
            impacts = []
            for n, x in result.by_name.items():
                base = sum(s.xva.cva for s in r.sets.values() if s.counterparty == n)
                impacts.append(
                    (n, usd(base, full=True), usd(x, full=True), amount_change(x - base))
                )
            table(["Name", "Base", "Stressed", "Δ CVA"], impacts)
            note(
                f"Largest absolute discrepancy between target and sample survival {result.max_survival_error:.2e}.",
                "rule",
            )
        with st.expander("Intensity specification"):
            st.latex(r"\Delta H_{i,p}=a_i\exp\{\beta\,\mathrm{clip}(Z_{i,p},-3,3)\}")
            st.latex(r"\frac{1}{N}\sum_p S_{i,p} e^{-\Delta H_{i,p}}=S^{\rm CDS}(t_{i+1})")
            note(
                "Z is the standardised exposure at the left endpoint. When its variance is negligible, the original marginal hazard applies. "
                "The bank’s hazard remains independent. Each loss uses the midpoint exposure including close-out."
            )


def precision(ws: Workspace) -> None:
    r = ws.result
    e = r.uncertainty
    stats(
        Metric("MC standard error", usd(e.se, full=True), "Total xVA", "accent"),
        Metric("95% lower", usd(e.lower, full=True), "Student t"),
        Metric("95% upper", usd(e.upper, full=True), "Student t"),
        Metric("Pairs", f"{e.pairs:,}", f"{r.batches} simulation batches"),
    )
    points = convergence(r)
    left, right = st.columns([1.56, 1])
    with left, st.container(key="panel-converge", height="stretch"):
        title("Convergence of total xVA", tag="Nested samples")
        p = palette()
        f = charts.figure(278, years=False)
        x = [str(v.pairs * 2) for v in points]
        f.add_scatter(
            x=x,
            y=[v.lower for v in points],
            line_width=0,
            mode="lines",
            showlegend=False,
            hoverinfo="skip",
        )
        f.add_scatter(
            x=x,
            y=[v.upper for v in points],
            line_width=0,
            mode="lines",
            fill="tonexty",
            fillcolor=charts.tint(p.blue, 0.19),
            name="95% interval",
            customdata=[v.lower for v in points],
            hovertemplate="95% interval  %{customdata:$,.0f} to %{y:$,.0f}<extra></extra>",
        )
        charts.line(f, x, [v.mean for v in points], "xVA", p.teal, markers=True)
        f.update_xaxes(type="category", unifiedhovertitle_text="%{x} paths")
        charts.money_axis(f)
        charts.render(
            f,
            "convergence",
            "Total xVA on nested path samples with 95% Student intervals.",
            private=ws.restricted,
        )
        note(
            "Each point uses the first complete pairs of this run. Estimates are correlated across sample sizes.",
            "rule",
        )
    with right, st.container(key="panel-converge-values", height="stretch"):
        title("Sampling precision")
        table(
            ["Paths", "xVA", "Std error"],
            [(f"{v.pairs * 2:,}", usd(v.mean, full=True), usd(v.se, full=True)) for v in points],
            height=309,
        )
        note(
            f"CVA standard error {usd(r.cva_uncertainty.se, full=True)}. The intervals exclude model, calibration and time-grid error."
        )
    note(
        f"Seed {r.settings.seed} · {len(r.grid.times):,} simulation dates · {len(r.grid.nodes)} report dates · grid {r.run_id}. "
        "Vary the seed and the number of intervals in Settings to investigate stability."
    )


def analytics(ws: Workspace) -> None:
    views = {"Components": components, "Wrong-way risk": credit_stress, "Convergence": precision}
    view = sections(
        "Valuation adjustments",
        "Bank-side credit value and internal transfer prices.",
        list(views),
        "costs",
    )
    views[view](ws)
