"""Reprice quote and model shocks on the base random draws. Show units in every table."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from xva_app import charts
from xva_app.design import (
    Metric,
    amount_change,
    cell,
    note,
    palette,
    sections,
    stats,
    table,
    title,
    usd,
)
from xva_app.scenarios import scenarios
from xva_app.state import Workspace
from xva_core.engine.results import COMPONENTS
from xva_core.risk import GREEKS, LADDERS, STRESSES, Impact, Shock, impact

# A rise in these measures is a cost. Their colours read the other way round.
RISK_MEASURES = ("Peak PFE 95%", "SA-CCR EAD")

METRICS: dict[str, Callable[[Impact], float]] = {
    "Total xVA": lambda v: v.xva.total,
    "Adjusted PV": lambda v: v.adjusted,
    "Clean PV": lambda v: v.clean,
    "CVA": lambda v: v.xva.cva,
    "Peak PFE 95%": lambda v: v.peak,
    "SA-CCR EAD": lambda v: v.ead,
}


def movement(ws: Workspace, item: Impact, key: str, height: int = 228) -> None:
    base = ws.result.profile
    p = palette()
    f = charts.compare(
        base.times,
        [("Stressed", item.stressed_profile.pfe95, p.gold), ("Base", base.pfe95, p.soft)],
        height=height,
        area=True,
    )
    charts.render(
        f,
        key,
        "Stressed versus base PFE 95% over the life of the portfolio.",
        private=ws.restricted,
    )


def risk_table(items: tuple[Impact, ...], selected: str) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        title("Scenario impact", tag="Δ USD")
        breakdown = st.segmented_control(
            "Measures",
            ["Portfolio", "xVA detail"],
            default="Portfolio",
            required=True,
            label_visibility="collapsed",
            key="filter-impact",
        )
    whole = breakdown == "Portfolio"
    measures = (
        ["Clean", "Total xVA", "Adjusted", "Peak 95%", "EAD"] if whole else [*COMPONENTS, "Total"]
    )
    rows = []
    for item in items:
        values = (
            [item.clean, item.xva.total, item.adjusted, item.peak, item.ead]
            if whole
            else [*item.xva.items().values(), item.xva.total]
        )
        rows.append(
            (
                cell(item.name, "accent" if item.name == selected else ""),
                cell(item.unit, "muted"),
                *[
                    amount_change(v, risk=name in ("Peak 95%", "EAD"))
                    for name, v in zip(measures, values, strict=True)
                ],
            )
        )
    table(["Scenario", "Applied move", *measures], rows, left=(0, 1), height=461)
    note(
        "All changes are shocked minus base. Green helps the bank and red hurts it, so a higher PFE or EAD is red. "
        "pp means percentage points. Monetary changes use the full displayed shock."
    )


def ranking(ws: Workspace, items: tuple[Impact, ...], family: str) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        title("Impact ranking" if family in ("Stresses", "Sensitivities") else "Impact by pillar")
        choice = st.selectbox(
            "Rank by", list(METRICS), width=165, label_visibility="collapsed", key="rank-" + family
        )
    p = palette()
    metric = METRICS[choice]
    ranked = (
        sorted(items, key=lambda v: abs(metric(v)), reverse=True)
        if family in ("Stresses", "Sensitivities")
        else items
    )
    short = {
        "Counterparty deterioration": "Credit & recovery",
        "EUR appreciation": "EUR up",
        "EUR depreciation": "EUR down",
    }
    labels = [short.get(v.name, v.name) for v in ranked]
    values = [metric(v) for v in ranked]
    xlim = max(0.01, max(abs(x) for x in values) * 1.12)
    f = charts.figure(max(276, 26 * len(items) + 25), years=False)
    f.add_bar(
        x=values,
        y=labels,
        orientation="h",
        width=0.58,
        marker_color=[p.teal if (x >= 0) != (choice in RISK_MEASURES) else p.bad for x in values],
        customdata=[v.unit for v in ranked],
        hovertemplate="%{y}<br>%{customdata}<br>Δ " + choice + "   %{x:$,.2f}<extra></extra>",
    )
    f.update_yaxes(
        type="category",
        autorange="reversed",
        tickmode="array",
        tickvals=labels,
        showgrid=False,
        tickfont={"size": 11.5, "color": p.text},
    )
    f.update_xaxes(
        range=[-xlim, xlim],
        tickformat="$.3~s",
        nticks=5,
        zeroline=True,
        zerolinecolor=p.muted,
        zerolinewidth=1,
        showgrid=True,
        gridcolor=p.grid,
    )
    charts.money_axis(f, horizontal=True)
    if not any(values):
        f.update_xaxes(tickmode="array", tickvals=[0])
    f.update_layout(margin={"l": 3, "r": 8, "t": 6, "b": 4}, hovermode="closest", showlegend=False)
    charts.render(
        f,
        "tornado-" + family.replace(" ", "-"),
        "Signed changes in " + choice + " under the displayed shocks.",
        private=ws.restricted,
    )
    worst = max(ranked, key=lambda v: abs(metric(v)))
    note(
        f"Largest move in {choice} · {worst.name}  {usd(metric(worst), signed=True, full=True)}",
        "rule",
    )


def risk_set(ws: Workspace, mode: str) -> None:
    family = mode
    if mode == "Buckets":
        with st.container(horizontal=True, vertical_alignment="center"):
            title(
                "Sensitivity by maturity",
                "Bump one quote by 1 bp, or 1 pp for FX volatility, and calibrate again.",
            )
            family = st.segmented_control(
                "Curve",
                list(LADDERS),
                default="Client CDS",
                required=True,
                label_visibility="collapsed",
                key="filter-strip",
            )
    s = ws.settings
    large = s.paths * len(ws.result.grid.times) > 2_500_000 or len(ws.book.trades) > 20
    # Credit shocks only change weights. A ladder of curve or FX shocks takes seconds.
    quick = family in ("Client CDS", "Bank CDS")
    if not large:
        quick |= family in ("Stresses", "Sensitivities")
    if family not in ws.failures and not quick:
        if not st.button(
            "Calculate "
            + {
                "Stresses": "stresses",
                "Sensitivities": "sensitivities",
            }.get(family, family),
            type="primary",
            icon=":material/functions:",
        ):
            note(
                f"On demand · {s.paths:,} paths per market shock, seed {s.seed}. No path reduction is applied."
            )
            if family in ("Stresses", "Sensitivities"):
                table(
                    ["Scenario", "Shock"],
                    [(v.name, v.unit) for v in (STRESSES if family == "Stresses" else GREEKS)],
                    left=(0, 1),
                )
            else:
                note(
                    "OIS buckets change clean value, exposure and discounting. CDS buckets recalibrate default weights, "
                    "keeping the same joint rate and FX paths. FX buckets bootstrap the spot volatility again."
                )
            return
    items = scenarios(ws, family)
    if errors := ws.failures.get(family):
        for error in errors:
            note(error, "warn")
    if not items:
        return
    left, right = st.columns([1.13, 1])
    with left, st.container(key="panel-tornado", height="stretch"):
        ranking(ws, items, family)
    with right, st.container(key="panel-stressed", height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            title("Peak exposure")
            default = next((i for i, v in enumerate(items) if v.name == "Flight to quality"), 0)
            selected = st.selectbox(
                "Inspect scenario",
                [i.name for i in items],
                index=default,
                label_visibility="collapsed",
                key="inspect-" + family,
                width=222,
            )
        v = next(i for i in items if i.name == selected)
        note(v.unit)
        movement(ws, v, "stress-comparison")
        stats(
            Metric("Δ peak PFE", usd(v.peak, signed=True)),
            Metric("Δ xVA", usd(v.xva.total, signed=True)),
            Metric("Δ adjusted", usd(v.adjusted, signed=True)),
        )
        if v.stressed_profile is ws.result.profile:
            note(
                "Exposure paths are unchanged. Only the discount-weighted cost calculation changes."
            )
    with st.container(key="panel-impact"):
        risk_table(items, selected)
    note(
        "Each scenario starts from the same portfolio and seed. OIS and CDS shocks rebuild the affected curves. "
        "Model parameters are held fixed unless the shock changes them. CSA terms and booked strikes stay fixed."
    )


def custom(ws: Workspace) -> None:
    left, right = st.columns([1, 1.33])
    with left, st.container(key="panel-shock-inputs"):
        title("Custom scenario", "All shifts are relative to the current run.")
        a, b = st.columns(2)
        usd_move = a.number_input("USD OIS (bp)", -500.0, 500.0, 75.0, step=5.0)
        eur_move = b.number_input("EUR OIS (bp)", -500.0, 500.0, 25.0, step=5.0)
        a, b = st.columns(2)
        cp = a.number_input("Client CDS (bp)", -500.0, 2000.0, 100.0, step=5.0)
        bank = b.number_input("Bank CDS (bp)", -500.0, 2000.0, 0.0, step=5.0)
        client = st.selectbox(
            "Client CDS and recovery scope",
            [None, *ws.result.names],
            format_func=lambda n: "All counterparties" if n is None else n,
            key="shock-client",
        )
        a, b = st.columns(2)
        spot = a.number_input("EUR/USD (%)", -80.0, 200.0, -8.0, step=1.0)
        vol = b.number_input("All volatilities (%)", -100.0, 300.0, 30.0, step=5.0)
        a, b = st.columns(2)
        f = a.number_input("Liquidity (bp)", -1000.0, 2000.0, 50.0, step=5.0)
        m = b.number_input("IM funding (bp)", -1000.0, 2000.0, 0.0, step=5.0)
        with st.expander("Additional assumptions"):
            twist = st.number_input(
                "USD twist (bp)",
                -500.0,
                500.0,
                0.0,
                step=5.0,
                help="Negative the selected amount at 1Y and positive at 10Y, linear between them.",
            )
            recovery = st.number_input("Client recovery (pp)", -99.0, 99.0, 0.0, step=1.0)
            corr = st.number_input("USD rate / FX correlation shift", -2.0, 2.0, 0.0, step=0.01)
        shock = Shock(
            "Custom",
            "User-defined moves",
            usd_move,
            eur_move,
            twist,
            cp,
            bank,
            spot,
            vol_pct=vol,
            funding_bp=f,
            im_bp=m,
            recovery_pp=recovery,
            corr_points=corr,
            client_name=client,
        )
        if st.button("Run custom shock", type="primary", width="stretch"):
            try:
                with st.spinner("Repricing the portfolio…"):
                    ws.scenario = impact(ws.result, shock)
                    ws.shock = shock
            except ValueError as exc:
                note(str(exc), "warn")
    with right, st.container(key="panel-custom-output"):
        value = ws.scenario
        if not value or shock != ws.shock:
            title("Base portfolio", "Run the proposed shock to compare results.")
            charts.render(
                charts.exposure(ws.result.profile, height=292),
                "shock-base",
                "Base exposure before applying any proposed shock.",
                private=ws.restricted,
            )
            note(
                "A 30% volatility shock multiplies every instantaneous volatility by 1.30. "
                "The base model and portfolio are unchanged."
            )
            return
        title("Base and stressed PFE", tag="95%")
        if client is not None:
            note(
                f"Client CDS and recovery shifts apply only to {client}. Market-wide shocks still affect the full book."
            )
        movement(ws, value, "custom-profile", 202)
        base = ws.result
        rows = [
            ("Clean MTM", base.clean, value.clean),
            *[(k, v, value.xva.items()[k]) for k, v in base.xva.items().items()],
            ("Total xVA", base.xva.total, value.xva.total),
            ("Peak PFE 95%", base.profile.peak, value.peak),
            ("SA-CCR EAD", base.ead, value.ead),
            ("Adjusted PV", base.adjusted, value.adjusted),
        ]
        table(
            ["Measure", "Base", "Stressed", "Change"],
            [
                (
                    n,
                    usd(a, full=True),
                    usd(a + d, full=True),
                    amount_change(d, risk=n in RISK_MEASURES),
                )
                for n, a, d in rows
            ],
            total=True,
        )


def risks(ws: Workspace) -> None:
    view = sections(
        "Risk & stress",
        "Reprice the book on common market paths.",
        ["Stresses", "Sensitivities", "Buckets", "Custom"],
        "risks",
    )
    if view == "Custom":
        custom(ws)
    else:
        risk_set(ws, view)
