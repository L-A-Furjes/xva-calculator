"""Curve evidence, quote-unit residuals and the distinction between fit and dynamics."""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from xva_app import charts
from xva_app.design import (
    Metric,
    cell,
    fmt,
    note,
    palette,
    pct,
    sections,
    stats,
    table,
    tenor,
    title,
)
from xva_app.state import Workspace
from xva_app.views.market_io import model, sources
from xva_core.curves import HWFit, OISCurve
from xva_core.engine.credit import credit_curves, model_for
from xva_core.pricing import Model, SpotVol, fx_forward_vol


def error_text(value: float) -> str:
    return "<0.0001" if abs(value) < 1e-4 else fmt(value, "+.4f")


def _curve_rows(curve: OISCurve) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    for t, rate, df in zip(curve.times, curve.rates, curve.dfs, strict=True):
        fitted = curve.par(t)
        rows.append(
            (
                tenor(t),
                pct(rate, 4),
                pct(curve.zero(t), 4),
                f"{df:.6f}",
                pct(curve.forward(t, t + 0.25), 4),
                pct(fitted, 4),
                error_text((fitted - rate) * 1e4),
            )
        )
    return rows


def curves(ws: Workspace) -> None:
    m = ws.market
    p = palette()
    fit_usd, fit_eur = m.usd_hw, m.eur_hw
    stats(
        Metric("USD 5Y zero", pct(m.usd.zero(5), 3), "SOFR", "accent"),
        Metric("EUR 5Y zero", pct(m.eur.zero(5), 3), "€STR"),
        Metric("EUR/USD", f"{m.spot:.5f}", "USD per EUR"),
        Metric("USD parameters", fit_usd.status, fit_usd.basis),
        Metric("EUR parameters", fit_eur.status, fit_eur.basis),
    )
    left, right = st.columns([1.62, 1])
    with left, st.container(key="panel-curves", height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            title("Overnight curves")
            view = st.segmented_control(
                "Curve type",
                ["Zero", "Discount", "3M forward", "Par OIS"],
                default="Zero",
                required=True,
                key="filter-rates",
                label_visibility="collapsed",
            )
        f = charts.figure(265)
        end = max(m.usd.times[-1], m.eur.times[-1])
        for curve, label, color in ((m.usd, "USD · SOFR", p.teal), (m.eur, "EUR · €STR", p.blue)):
            maturities = np.asarray(curve.times)
            t = np.unique(np.r_[np.linspace(0, curve.times[-1], 250), maturities])
            if view == "Par OIS":
                t = maturities
                y = np.array(curve.rates)
            elif view == "Discount":
                y = curve.df(t)
            elif view == "3M forward":
                t = np.unique(np.r_[t, maturities[maturities > 0.25] - 0.25])
                y = curve.forward(t, t + 0.25)
            else:
                y = curve.zero(t)
            charts.line(
                f,
                t,
                y,
                label,
                color,
                fmt=".6f" if view == "Discount" else ".4%",
                markers=view == "Par OIS",
            )
        f.update_yaxes(tickformat=".4f" if view == "Discount" else ".2%")
        charts.years_axis(f, end)
        charts.render(
            f, "ois", "SOFR and €STR " + str(view) + " curves by maturity.", private=ws.restricted
        )
        note(
            "Log discount factors are linear between OIS pillars. Zeros and three-month interval forwards are continuously compounded. "
            "The final instantaneous forward extends flat.",
            "rule",
        )
    with right, st.container(key="panel-curve-controls", height="stretch"):
        title("Curve checks", tag="Bootstrap")
        rows = []
        for code, curve in (("USD", m.usd), ("EUR", m.eur)):
            errors = (
                np.array([curve.par(t) - k for t, k in zip(curve.times, curve.rates, strict=True)])
                * 1e4
            )
            rows.append(
                (
                    code,
                    len(curve.times),
                    tenor(curve.times[-1]),
                    error_text(float(abs(errors).max())),
                )
            )
        table(["CCY", "Quotes", "Last", "Max |bp|"], rows)
        title("Active dynamics", tag="Pricing")
        v = model_for(m, ws.settings)
        table(
            ["Factor", "Mean reversion", "Annual σ"],
            [
                ("USD", f"{v.a_usd:.5f}", f"{v.sigma_usd * 1e4:.2f} bp"),
                ("EUR", f"{v.a_eur:.5f}", f"{v.sigma_eur * 1e4:.2f} bp"),
                ("EUR/USD", "—", spot_sigma(v.spot_vol)),
            ],
        )
        note(
            "A single OIS curve projects and discounts local cash flows in each currency. FX pricing assumes zero cross-currency basis."
        )
    with st.container(key="panel-pillar-data"):
        with st.container(horizontal=True, vertical_alignment="center"):
            title(
                "Repricing by pillar",
                "Par quotes use annual fixed payments with a final stub where needed.",
            )
            code = st.segmented_control(
                "Pillars",
                ["USD", "EUR"],
                default="USD",
                required=True,
                key="filter-rate-sets",
                label_visibility="collapsed",
            )
        table(
            ["Tenor", "OIS quote", "Zero rate", "Discount", "3M fwd", "Repriced", "Error bp"],
            _curve_rows(m.usd if code == "USD" else m.eur),
            height=308,
        )


def credit(ws: Workspace) -> None:
    m = ws.market
    with st.container(horizontal=True, vertical_alignment="center"):
        title(
            "Default curves",
            "Calibrated from running USD par CDS with quarterly premium and accrual on default.",
        )
        cp = st.selectbox(
            "Reference name", list(ws.result.names), width=224, label_visibility="collapsed"
        )
    terms = dict(ws.book.credits)[cp]
    client, bank = credit_curves(m, terms, ws.settings)
    stats(
        Metric("Client survival", pct(client.survival(5), 3), "5Y", "accent"),
        Metric("Bank survival", pct(bank.survival(5), 3), "5Y"),
        Metric(
            "Client recovery",
            pct(client.recovery, 1),
            f"CDS shift {fmt(terms.spread_bp, '+.1f')} bp",
        ),
        Metric("Bank recovery", pct(bank.recovery, 1), "Model input"),
    )
    p = palette()
    left, right = st.columns(2)
    for i, (column, heading) in enumerate(
        ((left, "CDS term structure"), (right, "Default profile"))
    ):
        with column, st.container(key=f"panel-credit-{i}", height="stretch"):
            with st.container(horizontal=True, vertical_alignment="center"):
                title(heading, tag="" if i else "bp")
                typ = (
                    st.segmented_control(
                        "Credit plot",
                        ["Survival", "Hazard"],
                        default="Survival",
                        required=True,
                        key="filter-credit",
                        label_visibility="collapsed",
                    )
                    if i
                    else "Spread"
                )
            f = charts.figure(248)
            for c, label, color in ((client, "Client", p.teal), (bank, "Bank", p.blue)):
                t = np.asarray(c.times)
                if typ == "Spread":
                    charts.line(
                        f,
                        t,
                        np.asarray(c.spreads) * 1e4,
                        label,
                        color,
                        fmt=".3f",
                        unit=" bp",
                        markers=True,
                    )
                elif typ == "Survival":
                    x = np.unique(np.r_[t, np.linspace(0, t[-1], 200)])
                    charts.line(f, x, c.survival(x), label, color, fmt=".4%")
                else:
                    charts.line(
                        f, np.r_[0, t], np.r_[c.hazards, c.hazards[-1]], label, color, fmt=".4%"
                    )
                    f.data[-1].line.shape = "hv"
            end = max(client.times[-1], bank.times[-1])
            charts.years_axis(f, end)
            f.update_yaxes(tickformat=".0f" if not i else ".2%")
            charts.render(
                f,
                f"credit-{i}",
                "Client and bank " + str(typ).lower() + " curves.",
                private=ws.restricted,
            )
    with st.container(key="panel-credit-fit"):
        with st.container(horizontal=True, vertical_alignment="center"):
            title(
                "CDS repricing",
                "Each hazard applies between the previous tenor and the stated maturity.",
            )
            view = st.segmented_control(
                "Issuer",
                ["Client", "Bank"],
                default="Client",
                required=True,
                key="filter-cds",
                label_visibility="collapsed",
            )
        c = client if view == "Client" else bank
        table(
            ["Term", "Spread bp", "Hazard", "Survival", "Default prob.", "Model bp", "Error bp"],
            [
                (
                    tenor(t),
                    f"{s * 1e4:.3f}",
                    pct(h, 4),
                    pct(c.survival(t), 4),
                    pct(1 - c.survival(t), 4),
                    f"{v * 1e4:.3f}",
                    error_text((v - s) * 1e4),
                )
                for t, s, h, v in zip(c.times, c.spreads, c.hazards, c.fitted, strict=True)
            ],
            height=313,
        )
        note(
            "Every name starts from one reference strip. The counterparty’s agreed shift is added before calibration."
        )


def spot_sigma(vol: SpotVol) -> str:
    low, high = min(vol.levels), max(vol.levels)
    return pct(low) if low == high else f"{100 * low:.2f}–{pct(high)}"


def fx_forwards(ws: Workspace) -> None:
    m = ws.market
    p = palette()
    title("Outright forwards", tag="USD per EUR")
    if not m.fx_forwards:
        note("No observations supplied for this comparison.", "warn")
        return
    t, observed, parity = (
        np.array(x)
        for x in zip(*((pt.time, pt.observed, pt.fitted) for pt in m.fx_forwards), strict=True)
    )
    f = charts.figure(235)
    charts.line(f, t, observed, "Observed", p.teal, markers=True, fmt=".5f")
    charts.line(f, t, parity, "Parity", p.blue, dash="dash", markers=True, fmt=".5f")
    charts.years_axis(f, float(t[-1]))
    f.update_yaxes(tickformat=".4f")
    charts.render(
        f, "fx-forwards", "Quoted forwards against interest parity.", private=ws.restricted
    )
    table(
        ["Term", "Observed", "Parity", "Δ pips"],
        [
            (tenor(x), f"{y:.5f}", f"{z:.5f}", fmt((z - y) * 1e4, "+.2f"))
            for x, y, z in zip(t, observed, parity, strict=True)
        ],
        height=258,
    )
    note(
        "Outrights are compared with covered interest parity. Differences do not calibrate an FX basis curve."
    )


def fx_volatility(ws: Workspace, v: Model) -> None:
    atm, spot = ws.market.fx_atm, v.spot_vol
    p = palette()
    title("ATM implied volatility", tag="Black")
    if atm.assumed:
        note("No observations supplied. The model assumes 10% at every expiry.", "warn")
        return
    t = np.array(atm.times)
    quoted = np.array(atm.vols)
    fitted = np.array([fx_forward_vol(v, x) for x in t])
    steps = list(spot.steps(float(t[-1])))
    f = charts.figure(235)
    charts.line(
        f,
        np.array([x for start, stop, _ in steps for x in (start, stop)]),
        np.array([level for *_, level in steps for _ in range(2)]),
        "Spot σ",
        p.gold,
        dash="dot",
        width=1.6,
        fmt=".3%",
    )
    charts.line(f, t, quoted, "Observed", p.teal, markers=True, fmt=".3%")
    charts.line(f, t, fitted, "Model", p.blue, dash="dash", markers=True, fmt=".3%")
    charts.years_axis(f, float(t[-1]))
    f.update_yaxes(tickformat=".1%")
    charts.render(
        f,
        "fx-volatility",
        "Quoted and model volatility by expiry, with the spot volatility behind them.",
        private=ws.restricted,
    )
    average = [
        math.sqrt(sum(level**2 * (stop - start) for start, stop, level in spot.steps(x)) / x)
        for x in atm.times
    ]
    table(
        ["Term", "Observed", "Model", "Spot σ", "From rates", "Δ vol bp"],
        [
            (
                tenor(x),
                pct(y, 3),
                pct(z, 3),
                pct(float(spot.at(np.nextafter(x, 0))), 3),
                f"{fmt((z - s) * 100, '+.2f')} pp",
                error_text((z - y) * 1e4),
            )
            for x, y, z, s in zip(atm.times, quoted, fitted, average, strict=True)
        ],
        height=258,
    )
    if ws.settings.fx_vol is not None:
        note("A flat manual volatility replaces the quotes. See Model to restore them.", "warn")
    elif np.abs(fitted - quoted).max() > 1e-6:
        note(
            "At least one quote is out of reach. Its total variance is below what the earlier expiries already imply.",
            "warn",
        )
    else:
        note(
            "One spot volatility per interval reprices every quote. The column From rates is the part of a quote that comes "
            "from random USD and EUR rates and their correlation with spot. There is no smile."
        )


def fx(ws: Workspace) -> None:
    m = ws.market
    v = model_for(m, ws.settings)
    source = (
        "Manual override"
        if ws.settings.fx_vol is not None
        else "Model assumption"
        if m.fx_atm.assumed
        else f"{len(m.fx_atm.times)} ATM quotes"
    )
    stats(
        Metric("EUR/USD spot", f"{m.spot:.5f}", "USD per EUR", "accent"),
        Metric("1Y forward", f"{m.fx_forward(1):.5f}", "Zero basis"),
        Metric("1Y carry", fmt((m.fx_forward(1) - m.spot) * 1e4, "+.1f"), "Forward points"),
        Metric("1Y Black vol", pct(fx_forward_vol(v, 1), 3), "Includes rates"),
        Metric("Spot volatility", spot_sigma(v.spot_vol), source),
    )
    left, right = st.columns(2)
    with left, st.container(key="panel-fx-forwards", height="stretch"):
        fx_forwards(ws)
    with right, st.container(key="panel-fx-vols", height="stretch"):
        fx_volatility(ws, v)


def matrix(fit: HWFit, metric: str, surface: bool) -> go.Figure:
    p = palette()
    residual = metric == "Residual"
    xs = sorted({x.tenor for x in fit.points})
    ys = sorted({y.expiry for y in fit.points})
    z = np.full((len(ys), len(xs)), np.nan)
    for point in fit.points:
        value = (
            point.residual_bp
            if residual
            else (point.observed if metric == "Observed" else point.fitted)
        )
        if value is not None:
            z[ys.index(point.expiry), xs.index(point.tenor)] = value if residual else value * 1e4
    f = charts.figure(354, years=False)
    hover = "Expiry %{y:g}Y · Swap %{x:g}Y<br>" + metric + "  %{z:.3f} bp/√Y<extra></extra>"
    colors = (
        [[0, p.bad], [0.5, p.raised], [1, p.blue]]
        if residual
        else [[0, p.raised], [0.55, p.blue], [1, p.teal]]
    )
    scale = float(np.nanmax(np.abs(z))) if residual else 0
    if surface:
        f.add_surface(
            x=xs,
            y=ys,
            z=z,
            colorscale=colors,
            hovertemplate=hover,
            showscale=False,
            cmid=0 if residual else None,
            connectgaps=False,
        )
        axes = {
            "backgroundcolor": p.paper,
            "gridcolor": p.line,
            "showbackground": True,
            "zeroline": False,
            "tickfont": {"size": 10, "color": p.muted},
            "title_font": {"size": 11},
        }
        f.update_layout(
            scene={
                "xaxis": dict(**axes, title="Swap (Y)"),
                "yaxis": dict(**axes, title="Expiry (Y)"),
                "zaxis": dict(**axes, title="bp/√Y"),
                "bgcolor": p.paper,
                "camera_eye": {"x": 1.37, "y": -1.41, "z": 1.14},
                "aspectmode": "manual",
                "aspectratio": {"x": 1.21, "y": 1.04, "z": 0.62},
            },
            margin={"l": 0, "r": 0, "t": 0, "b": 0},
            hovermode="closest",
        )
    else:
        # Printed values remain legible across the entire colour ramp.
        light = st.context.theme.type == "light"
        levels = ["#E8EFF7", "#AAC9E6", "#6CC4B7"] if light else ["#172332", "#20486D", "#16685F"]
        if residual:
            levels = (
                ["#ECA6A6", "#EFF3F6", "#89BEEF"] if light else ["#823F49", "#172332", "#255784"]
            )
        colors = [[i / 2, v] for i, v in enumerate(levels)]
        text = np.array(
            [
                ["—" if math.isnan(n) else fmt(n, "+.2f") if residual else f"{n:.2f}" for n in row]
                for row in z
            ]
        )
        # Category axes leave equal room for quoted tenors with very different spacing.
        xlab = [tenor(x) for x in xs]
        ylab = [tenor(y) for y in ys]
        f.add_heatmap(
            x=xlab,
            y=ylab,
            z=z,
            colorscale=colors,
            zmin=-scale if scale else None,
            zmax=scale if scale else None,
            text=text,
            texttemplate="%{text}" if len(xs) <= 8 and len(ys) <= 10 else None,
            textfont={
                "family": charts.MONO,
                "size": 12,
                "color": p.text,
            },
            xgap=3,
            ygap=3,
            showscale=False,
            hoverongaps=False,
            hovertemplate="Expiry %{y} · Swap %{x}<br>"
            + metric
            + "  %{z:.3f} bp/√Y<extra></extra>",
        )
        f.update_yaxes(
            showgrid=False,
            type="category",
            autorange="reversed",
            title_text="Expiry",
            title_font_size=11,
        )
        f.update_xaxes(type="category", title_text="Swap tenor", title_font_size=11)
        f.update_layout(hovermode="closest", margin={"t": 6, "r": 4, "l": 8, "b": 8})
    return f


def swaptions(ws: Workspace) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        title(
            "ATM normal swaptions", "One-factor Hull–White fit on compatible overnight instruments."
        )
        ccy = st.segmented_control(
            "Swaption currency",
            ["USD", "EUR"],
            default="USD",
            required=True,
            key="filter-vol-ccy",
            label_visibility="collapsed",
        )
    fit = ws.market.usd_hw if ccy == "USD" else ws.market.eur_hw
    stats(
        Metric("Origin", fit.status, fit.basis),
        Metric("Mean reversion", f"{fit.a:.5f}", "Per year"),
        Metric("HW σ", f"{fit.sigma * 1e4:.3f}", "bp/√Y"),
        Metric(
            "Normal RMSE",
            f"{fit.rmse_bp:.3f} bp" if fit.calibrated else "Unavailable",
            "Per √year",
            "accent",
        ),
    )
    note(fit.reason, "warn" if not fit.calibrated or fit.at_bound else "")
    if not any(point.observed is not None for point in fit.points):
        note("This grid has no usable quotes. Model parameters remain explicitly assumed.", "warn")
        return
    left, right = st.columns([1.25, 1])
    with left, st.container(key="panel-vol-map", height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            options = ["Observed", "Model", "Residual"] if fit.calibrated else ["Observed"]
            metric = st.segmented_control(
                "Volatility view",
                options,
                default="Observed",
                required=True,
                key="filter-fit-" + str(ccy),
                label_visibility="collapsed",
            )
            surface = st.toggle("3D", key="surface-" + str(ccy))
        shape = (len({q.tenor for q in fit.points}), len({q.expiry for q in fit.points}))
        if shape[0] * shape[1] > 10_000 or max(shape) > 100:
            note(
                "This grid is too large for a readable surface. Inspect the individual quotes in the table.",
                "warn",
            )
        else:
            f = matrix(fit, metric, surface)
            charts.render(
                f,
                "swaption-map",
                "Normal volatility matrix in basis points per square-root year.",
                private=ws.restricted,
            )
        note(
            f"{fit.basis} · bp/√Y. Residual = model − observed. Missing values are excluded."
            if fit.calibrated
            else f"{fit.basis} · display only, in bp/√Y. These observations are outside the rate calibration.",
            "rule",
        )
    with right, st.container(key="panel-vol-inputs", height="stretch"):
        title("Quote-level evidence", tag="bp/√Y")
        rows = []
        for x in fit.points:
            values = [f"{v * 1e4:.3f}" if v is not None else "—" for v in (x.observed, x.fitted)]
            err = (
                cell(fmt(x.residual_bp, "+.3f"), "blue" if x.residual_bp > 0 else "negative")
                if x.residual_bp is not None
                else "—"
            )
            rows.append((tenor(x.expiry), tenor(x.tenor), *values, err))
        table(["Expiry", "Swap", "Observed", "Fit", "Error"], rows, height=349)
        note(
            "The fit uses the option’s expiry-forward measure and exact model bond prices. The matrix describes the source fit before manual overrides."
            if fit.calibrated
            else "No fit or residual is reported. The pricing dynamics use model assumptions."
        )


def markets(ws: Workspace) -> None:
    views = {
        "Curves": curves,
        "Credit": credit,
        "FX": fx,
        "Swaptions": swaptions,
        "Model": model,
        "Data & import": sources,
    }
    view = sections(
        "Market data & calibration",
        "Curve construction, pricing inputs and fit diagnostics.",
        list(views),
        "market",
    )
    s = ws.settings
    if any(n is not None for n in (s.a_usd, s.a_eur, s.sigma_usd, s.sigma_eur, s.fx_vol)):
        note(
            "Manual dynamics are active. Swaption residuals still describe the original fit. See Model for the applied values.",
            "warn",
        )
    if ws.historical:
        note(
            "Historical correlation proxies have been used in this session. Reset the demo for a clean synthetic state.",
            "warn",
        )
    views[view](ws)
