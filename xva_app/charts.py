"""House plotting conventions. All hover amounts remain in unscaled USD."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from xva_app.design import palette, tenor, usd
from xva_core.engine.results import Profile, Result

FONT = "Inter, Arial, sans-serif"
MONO = "Plex Mono, monospace"


def tint(color: str, opacity: float) -> str:
    rgb = [int(color[i : i + 2], 16) for i in [1, 3, 5]]
    return f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{opacity})"


def figure(height: int = 290, *, years: bool = True) -> go.Figure:
    p = palette()
    fig = go.Figure()
    fig.update_layout(
        template="none",
        height=height,
        margin={"l": 8, "r": 14, "t": 18, "b": 8},
        paper_bgcolor=p.paper,
        plot_bgcolor=p.paper,
        font={"family": FONT, "size": 12, "color": p.muted},
        separators=".,",
        hovermode="x unified",
        dragmode="zoom",
        legend={
            "orientation": "h",
            "traceorder": "normal",
            "y": 1.04,
            "yanchor": "bottom",
            "x": 0,
            "xanchor": "left",
            "font": {"size": 11.5, "color": p.text},
            "tracegroupgap": 3,
            "bgcolor": "rgba(0,0,0,0)",
            "itemwidth": 30,
        },
        hoverlabel={
            "bgcolor": p.raised,
            "bordercolor": p.line,
            "font": {"color": p.text, "family": FONT, "size": 12},
        },
    )
    common = {
        "showline": False,
        "ticks": "",
        "zeroline": False,
        "automargin": True,
        "tickfont": {"family": FONT, "size": 11, "color": p.muted},
        "fixedrange": False,
    }
    fig.update_xaxes(
        **common,
        showgrid=False,
        ticksuffix="Y" if years else "",
        hoverformat=".2f" if years else None,
        nticks=9,
    )
    fig.update_yaxes(
        **common,
        showgrid=True,
        gridcolor=p.grid,
        gridwidth=1,
        nticks=6,
        tickformat="~s",
        ticklabelstandoff=6,
    )
    return fig


def money_axis(fig: go.Figure, *, horizontal: bool = False) -> None:
    """Format small cash changes as dollars and cents, never SI millidollars."""
    update = fig.update_xaxes if horizontal else fig.update_yaxes
    update(
        tickprefix="$",
        tickformatstops=[
            {"dtickrange": [None, 1], "value": ",.2f"},
            {"dtickrange": [1, 1000], "value": ",.0f"},
            {"dtickrange": [1000, None], "value": ".4~s"},
        ],
    )


def render(fig: go.Figure, key: str, alt: str, *, private: bool = False) -> None:
    options = {
        "displaylogo": False,
        "displayModeBar": False if private else "hover",
        "scrollZoom": False,
        "responsive": True,
        "modeBarButtonsToRemove": [
            "pan2d",
            "lasso2d",
            "select2d",
            "toggleSpikelines",
            "autoScale2d",
            "zoomIn2d",
            "zoomOut2d",
        ],
        "toImageButtonOptions": {"format": "png", "scale": 3, "filename": "xva-" + key},
    }
    st.plotly_chart(fig, key=key, theme=None, width="stretch", config=options, alt=alt)


def line(
    fig: go.Figure,
    dates: np.ndarray | Sequence[str] | Sequence[float],
    amounts: np.ndarray | Sequence[float],
    name: str,
    color: str,
    *,
    dash: str = "solid",
    width: float = 2,
    fill: float = 0,
    fmt: str = "$,.0f",
    markers: bool = False,
    unit: str = "",
    visible: bool | str = True,
) -> None:
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=amounts,
            mode="lines+markers" if markers else "lines",
            name=name,
            line={"color": color, "width": width, "dash": dash, "simplify": False},
            marker={"size": 5},
            visible=visible,
            fill="tozeroy" if fill else None,
            fillcolor=tint(color, fill),
            hovertemplate=f"{name}   %{{y:{fmt}}}{unit}<extra></extra>",
        )
    )


def years_axis(fig: go.Figure, end: float) -> None:
    if end <= 1:
        labels = [0, *(t / 12 for t in (1, 3, 6, 9, 12) if t / 12 <= end + 1e-10)]
    else:
        step = 1 if end <= 9 else 2 if end <= 18 else 5
        labels = list(np.arange(0, end + 1e-10, step))
    if end - labels[-1] > max(0.001, 0.08 * end):
        labels.append(end)
    fig.update_xaxes(
        range=[0, end],
        tickmode="array",
        tickvals=labels,
        ticktext=[tenor(float(t)) if t else "0" for t in labels],
        ticksuffix="",
        unifiedhovertitle_text="Year %{x:.3f}",
    )


def exposure(
    profile: Profile,
    *,
    overlay: Profile | None = None,
    comparison: str = "No CSA",
    height: int = 279,
    bands: bool = False,
) -> go.Figure:
    p = palette()
    f = figure(height)
    t = profile.times
    if overlay is None:
        line(f, t, profile.pfe99, "PFE 99%", p.soft, dash="dot", width=1.4)
    else:
        line(f, t, overlay.pfe95, comparison + " · 95%", p.soft, dash="dash", width=1.6)
    line(f, t, profile.pfe95, "PFE 95%", p.blue, fill=0.07, width=2)
    f.data[-1].legendgroup = "pfe"
    if bands:
        lower, upper = profile.epe_interval
        f.add_trace(
            go.Scatter(
                x=t,
                y=lower,
                mode="lines",
                line_width=0,
                hoverinfo="skip",
                showlegend=False,
            )
        )
        f.add_trace(
            go.Scatter(
                x=t,
                y=upper,
                mode="lines",
                line_width=0,
                fill="tonexty",
                fillcolor=tint(p.teal, 0.28),
                name="EE 95% CI",
                hoverinfo="skip",
            )
        )
    line(f, t, profile.epe, "EPE", p.teal, fill=0.16, width=2.3)
    line(f, t, profile.ene, "ENE", p.bad, fill=0.075, width=1.65)
    if overlay is not None:
        line(f, t, overlay.epe, comparison + " · EPE", p.gold, dash="dot", width=1.5)
    f.update_yaxes(zeroline=True, zerolinecolor=p.line, zerolinewidth=1.5, tickprefix="$")
    years_axis(f, float(t[-1]))
    mark_peak(f, profile)
    money_axis(f)
    if not any(
        curve.epe.any() or curve.ene.any() for curve in (profile, overlay) if curve is not None
    ):
        f.update_yaxes(range=[-1, 1], tickmode="array", tickvals=[0])
        f.add_annotation(
            text="Zero exposure on every report date",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.65,
            showarrow=False,
            font={"color": p.muted, "size": 12},
        )
    return f


def mark_peak(f: go.Figure, profile: Profile) -> None:
    p = palette()
    x, y = profile.peak_time, profile.peak
    if y <= 1e-6:
        return
    f.add_trace(
        go.Scatter(
            x=[x],
            y=[y],
            mode="markers",
            marker={"size": 8, "color": p.blue, "line": {"color": p.paper, "width": 2}},
            showlegend=False,
            hoverinfo="skip",
            legendgroup="pfe",
        )
    )
    position = "top left" if x > profile.times[-1] * 0.6 else "top right"
    f.add_trace(
        go.Scatter(
            x=[x],
            y=[y],
            mode="text",
            text=["  " + usd(y) + "  "],
            textfont={"family": MONO, "color": p.blue, "size": 11, "shadow": "0 0 4px " + p.paper},
            textposition=position,
            hoverinfo="skip",
            showlegend=False,
            legendgroup="pfe",
        )
    )


def compare(
    times: np.ndarray,
    series: Sequence[tuple[str, np.ndarray, str]],
    *,
    height: int = 268,
    signed_axis: bool = False,
    area: bool = False,
) -> go.Figure:
    f = figure(height)
    for i, (name, values, color) in enumerate(series):
        line(
            f,
            times,
            values,
            name,
            color,
            fill=0.09 if area and i == 0 else 0,
            width=2.35 if i == 0 else 1.8,
            dash="dash" if i == 1 else "solid",
        )
    f.update_yaxes(
        tickprefix="$", rangemode="tozero", zeroline=signed_axis, zerolinecolor=palette().line
    )
    years_axis(f, float(times[-1]))
    money_axis(f)
    if not any(np.any(a) for _, a, _ in series):
        f.update_yaxes(range=[-1, 1], tickmode="array", tickvals=[0])
    return f


def waterfall(r: Result, height: int = 279) -> go.Figure:
    """Floating bars show exact changes. Diamonds mark absolute clean and adjusted PV."""
    return bridge(r.clean, r.xva.items(), "Clean", "Adjusted", height)


def bridge(start: float, steps: dict[str, float], first: str, last: str, height: int) -> go.Figure:
    p = palette()
    f = figure(height, years=False)
    levels = np.cumsum([start, *steps.values()])
    lo, hi = float(levels.min()), float(levels.max())
    pad = max((hi - lo) * 0.085, abs(start) * 0.0001, 1)
    labels = [first, *steps, last]
    n = len(labels)
    for i, lev in enumerate(levels):
        f.add_shape(
            type="line",
            x0=lev,
            x1=lev,
            y0=i,
            y1=i + 1,
            layer="below",
            line={"color": p.muted, "width": 1, "dash": "dot"},
        )
    for i, (name, y) in enumerate(zip(labels, [start, *steps.values(), levels[-1]], strict=True)):
        total = i in (0, n - 1)
        color = (
            (p.blue if not i else p.teal)
            if total
            else p.good
            if y > 0
            else p.bad
            if y < 0
            else p.muted
        )
        amount = usd(float(y), signed=not total, full=True)
        if total or y == 0:
            f.add_trace(
                go.Scatter(
                    y=[i],
                    x=[y if total else levels[i]],
                    mode="markers",
                    marker={
                        "symbol": "diamond" if total else "line-ns",
                        "size": 11,
                        "color": color,
                        "line_width": 2,
                    },
                    hovertemplate=f"{name}  {amount}<extra></extra>",
                )
            )
        else:
            f.add_trace(
                go.Bar(
                    y=[i],
                    x=[y],
                    base=[levels[i - 1]],
                    orientation="h",
                    width=0.47,
                    marker={"color": color, "line": {"width": 0.7, "color": color}},
                    hovertemplate=f"{name}  {amount}<br>Balance  {usd(float(levels[i]), full=True)}<extra></extra>",
                )
            )
        f.add_annotation(
            x=1,
            xref="paper",
            xanchor="right",
            xshift=max(95, 13 + 8 * max(len(usd(float(x), full=True)) for x in levels)),
            y=i,
            yref="y",
            text=amount,
            font={"family": MONO, "color": color if not total else p.text, "size": 12},
            showarrow=False,
        )
    f.update_layout(
        margin={
            "l": 4,
            "r": max(96, 14 + 8 * max(len(usd(float(x), full=True)) for x in levels)),
            "t": 8,
            "b": 9,
        },
        barmode="overlay",
        showlegend=False,
        hovermode="closest",
    )
    f.update_yaxes(
        tickmode="array",
        tickvals=list(range(n)),
        ticktext=labels,
        tickfont={"color": p.text, "family": FONT, "size": 12},
        range=[n - 0.5, -0.5],
        showgrid=False,
        ticklabelstandoff=9,
        fixedrange=True,
    )
    f.update_xaxes(
        range=[lo - pad, hi + pad],
        nticks=5,
        tickformat=".3~s",
        tickprefix="$",
        showgrid=True,
        gridcolor=p.grid,
        fixedrange=True,
    )
    money_axis(f, horizontal=True)
    if lo == hi:
        f.update_xaxes(tickmode="array", tickvals=[lo], tickprefix="", ticktext=[usd(lo)])
    return f
