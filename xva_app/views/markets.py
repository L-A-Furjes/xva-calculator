"""Curve evidence, quote-unit residuals and the distinction between fit and dynamics."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from xva_app import charts
from xva_app.design import Metric, cell, note, palette, pct, sections, stats, table, tenor, title
from xva_app.state import Workspace, update
from xva_app.views.market_io import model, sources
from xva_core.curves import HWFit, OISCurve
from xva_core.engine.credit import credit_curves, model_for
from xva_core.pricing import fit_fx_vol, fx_forward_vol


def error_text(value: float) -> str:
    return "<0.0001" if abs(value) < 1e-4 else f"{value:+.4f}"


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
                ("EUR/USD", "—", pct(v.fx_vol, 3)),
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
        Metric("Client recovery", pct(client.recovery, 1), f"CDS shift {terms.spread_bp:+.1f} bp"),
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


def fx_calibration(ws: Workspace) -> None:
    s = ws.settings
    v = model_for(ws.market, s)
    quotes = [(q.time, q.observed) for q in ws.market.fx_vols]
    with st.container(key="panel-fx-fit"):
        with st.container(horizontal=True, vertical_alignment="center"):
            title(
                "Flat FX diffusion", tag="ATM variance fit" if s.fit_fx else "Calibration preview"
            )
            if s.fit_fx and st.button("Use ATM proxy", key="fx-proxy"):
                update(ws, settings=replace(s, fit_fx=False), message="FX proxy restored")
        try:
            fit = fit_fx_vol(v, quotes)
        except ValueError as exc:
            note(str(exc), "warn")
            return
        current = np.array([fx_forward_vol(v, t) - vol for t, vol in quotes])
        stats(
            Metric("ATM expiries", str(len(quotes)), "Equal weights"),
            Metric("Fitted diffusion", pct(fit.sigma, 4), "Spot σ"),
            Metric(
                "Active vol RMSE",
                f"{np.sqrt((current**2).mean()) * 1e4:.2f} bp",
                "Black volatility",
            ),
            Metric("Fitted vol RMSE", f"{fit.rmse_bp:.2f} bp", "Black volatility"),
        )
        note(
            "The fit minimises squared errors in annualised Black variance. It uses both rate models and their FX correlations. "
            "Delivery is at expiry. One constant diffusion cannot reproduce a full term structure or smile."
        )
        if not s.fit_fx and st.button("Apply FX fit and run", key="fx-fit", type="primary"):
            update(
                ws, settings=replace(s, fit_fx=True, fx_vol=None), message="FX variance fit applied"
            )


def fx(ws: Workspace) -> None:
    m = ws.market
    v = model_for(m, ws.settings)
    p = palette()
    source = (
        "ATM variance fit"
        if ws.settings.fit_fx
        else "Manual override"
        if ws.settings.fx_vol is not None
        else "ATM proxy"
        if m.fx_vols
        else "Model assumption"
    )
    stats(
        Metric("EUR/USD spot", f"{m.spot:.5f}", "USD per EUR", "accent"),
        Metric("1Y forward", f"{m.fx_forward(1):.5f}", "Zero basis"),
        Metric("1Y carry", f"{(m.fx_forward(1) - m.spot) * 1e4:+.1f}", "Forward points"),
        Metric("Spot diffusion", pct(v.fx_vol, 3), source),
        Metric("1Y Black vol", pct(fx_forward_vol(v, 1), 3), "Includes rates"),
    )
    left, right = st.columns(2)
    for col, name, points, is_vol in (
        (left, "Outright forwards", m.fx_forwards, False),
        (right, "ATM implied volatility", m.fx_vols, True),
    ):
        with col, st.container(key="panel-fx-" + str(int(is_vol)), height="stretch"):
            title(name, tag="Black" if is_vol else "USD per EUR")
            if not points:
                note("No observations supplied for this comparison.", "warn")
                continue
            t = np.asarray([pt.time for pt in points])
            observed = np.asarray([pt.observed for pt in points])
            fitted = np.asarray([fx_forward_vol(v, x) if is_vol else m.fx_forward(x) for x in t])
            f = charts.figure(235)
            fmt = ".3%" if is_vol else ".5f"
            charts.line(f, t, observed, "Observed", p.teal, markers=True, fmt=fmt)
            charts.line(f, t, fitted, "Model", p.blue, dash="dash", markers=True, fmt=fmt)
            charts.years_axis(f, float(t[-1]))
            f.update_yaxes(tickformat=".2%" if is_vol else ".4f")
            charts.render(
                f,
                "fx-comparison-" + str(is_vol),
                name + " against the model at quoted tenors.",
                private=ws.restricted,
            )
            rows = [
                (tenor(x), format(y, fmt), format(z, fmt), f"{(z - y) * 1e4:+.2f}")
                for x, y, z in zip(t, observed, fitted, strict=True)
            ]
            table(
                ["Term", "Observed", "Model", "Δ vol bp" if is_vol else "Δ pips"], rows, height=258
            )
            note(
                "Model Black volatility includes rate and spot covariance. The default proxy uses the ATM quote nearest one year."
                if is_vol
                else "Outrights are compared with covered interest parity. Differences do not calibrate an FX basis curve."
            )
    if m.fx_vols:
        fx_calibration(ws)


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
                ["—" if math.isnan(n) else f"{n:+.2f}" if residual else f"{n:.2f}" for n in row]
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
                cell(f"{x.residual_bp:+.3f}", "blue" if x.residual_bp > 0 else "negative")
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
