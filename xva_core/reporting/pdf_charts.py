"""Vector charts. All ordinates come from calculated values at actual observation dates."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, floor, fsum, log10

import numpy as np
from reportlab.lib.colors import Color, HexColor

from xva_core.engine.grid import Array
from xva_core.risk import Impact

from .pdf_style import (
    BODY,
    BODY_TEXT,
    BOLD,
    HEIGHT,
    INK,
    LEFT,
    MUTED,
    PALE,
    PALE_TEAL,
    REG,
    RIGHT,
    RULE,
    Paper,
    measure,
    number,
    short_label,
    term,
    tone,
)


@dataclass(frozen=True)
class Trace:
    label: str
    values: Array
    color: Color
    dash: tuple[float, ...] = ()
    band: tuple[Array, Array] | None = None


def _step(span: float, count: int) -> float:
    candidate = span / count
    magnitude = 10 ** floor(log10(candidate))
    return float(next(n * magnitude for n in (1, 2, 2.5, 5, 10) if n * magnitude >= candidate))


def _dates(horizon: float) -> list[float]:
    if horizon <= 8 and horizon.is_integer():
        return list(np.linspace(0, horizon, int(horizon) + 1))
    stride = _step(horizon, 6)
    return [float(t) for t in np.arange(0, horizon * 0.9, stride)] + [horizon]


def line_chart(
    p: Paper,
    title: str,
    times: Array,
    traces: Sequence[Trace],
    height: float,
    *,
    rates: bool = False,
    peak: int | None = None,
) -> None:
    """Scale axes to the values, draw all points once and preserve exact maturity cliffs."""
    p.require(height)
    top = p.y
    bottom = top + height - 31
    x0 = LEFT + 43
    x1 = RIGHT - 12
    y0 = top + 50
    arrays = [s.values for s in traces] + [edge for s in traces if s.band for edge in s.band]
    if not all(np.isfinite(a).all() for a in [times, *arrays]):
        raise ValueError("Cannot plot non-finite report data.")
    raw_low = min(float(a.min()) for a in arrays)
    raw_high = max(float(a.max()) for a in arrays)
    low, high = min(raw_low, 0), max(raw_high, 0)
    if rates and raw_high > raw_low:
        low, high = raw_low, raw_high
    flat = low == high
    if flat:
        low, high = 0.0, 1.0
    step = _step(high - low, 5)
    low = floor(low / step) * step
    high = ceil(high / step) * step
    top_value = max(abs(low), abs(high))
    units = [(1e12, "USD tn"), (1e9, "USD bn"), (1e6, "USD m"), (1e3, "USD k"), (1.0, "USD")]
    scale, label = (
        (0.01, "% p.a.") if rates else next((d, u) for d, u in units if top_value >= d or d == 1)
    )
    p.heading(title, label)
    c = p.c
    start = LEFT
    for series in traces:
        if series.band:
            p.fill(start, top + 26, 16, 8, PALE_TEAL)
        c.setDash(list(series.dash))
        p.line(start, top + 30, start + 16, top + 30, series.color, 1.45)
        c.setDash()
        p.write(start + 21, top + 32.8, series.label, 8.0, BODY_TEXT)
        start += 39 + measure(series.label, 8.0)

    def ypos(v: float) -> float:
        return bottom - (v - low) * (bottom - y0) / (high - low)

    for i in range(round((high - low) / step) + 1):
        v = low + i * step
        y = ypos(v)
        label = f"{v / scale:.5g}" if abs(v) > step * 1e-8 else "0"
        p.write(x0 - 8, y + 2.8, label.replace("-", "−"), 7.8, MUTED, right=True, limit=34)
        p.line(x0, y, x1, y, RULE, 0.45)

    horizon = float(times[-1])
    xs = x0 + (x1 - x0) * times / horizon
    for t in _dates(horizon):
        x = x0 + (x1 - x0) * t / horizon
        tag = term(t)
        start = min(RIGHT - measure(tag, 7.7), x - measure(tag, 7.7) / 2)
        p.write(start, bottom + 15, tag, 7.7, MUTED)
        p.line(x, bottom, x, bottom + 3)

    c.saveState()
    c.setLineJoin(1)
    for s in traces:
        if not s.band:
            continue
        lower, upper = s.band
        shape = c.beginPath()
        shape.moveTo(x0, HEIGHT - ypos(lower[0]))
        for x, v in zip(xs[1:], lower[1:], strict=True):
            shape.lineTo(x, HEIGHT - ypos(v))
        for x, v in zip(xs[::-1], upper[::-1], strict=True):
            shape.lineTo(x, HEIGHT - ypos(v))
        shape.close()
        c.setFillColor(PALE_TEAL)
        c.drawPath(shape, stroke=0, fill=1)
    if low <= 0 <= high:
        p.line(x0, ypos(0), x1, ypos(0), MUTED, 0.6)
    for s in traces:
        path = c.beginPath()
        path.moveTo(x0, HEIGHT - ypos(s.values[0]))
        for x, v in zip(xs[1:], s.values[1:], strict=True):
            path.lineTo(x, HEIGHT - ypos(v))
        c.setStrokeColor(s.color)
        c.setLineWidth(1.05 if s.dash else 1.5)
        c.setDash(list(s.dash))
        c.drawPath(path, stroke=1, fill=0)
    if flat:
        p.write(x0 + 8, y0 + 17, "All displayed measures are zero.", 8, MUTED)
    elif peak is not None:
        series = traces[peak]
        ix = int(np.argmax(series.values))
        c.setDash()
        c.setStrokeColor(HexColor("#FFFFFF"))
        c.setFillColor(series.color)
        c.setLineWidth(1.1)
        c.circle(xs[ix], HEIGHT - ypos(series.values[ix]), 3.2, stroke=1, fill=1)
    c.restoreState()
    p.y = top + height


def bridge(p: Paper) -> None:
    """Horizontal waterfall, with the two price endpoints shown as dots."""
    r = p.r
    p.require(237)
    p.heading("Valuation bridge", "USD   /   signed bank value")
    left = LEFT + 91
    right = RIGHT - 209
    p.fill(LEFT, p.y, BODY, 21, PALE)
    p.write(LEFT + 6, p.y + 13.5, "Item", 7.6, BODY_TEXT, BOLD)
    p.write(left, p.y + 13.5, "Movement in value", 7.6, BODY_TEXT, BOLD)
    p.write(RIGHT - 114, p.y + 13.5, "Change", 7.6, BODY_TEXT, BOLD, right=True)
    p.write(RIGHT - 6, p.y + 13.5, "Running PV", 7.6, BODY_TEXT, BOLD, right=True)
    p.y += 21
    changes = list(r.xva.items().values())
    names = ["Clean MTM", *r.xva.items(), "Adjusted"]
    running = [r.clean + fsum(changes[:i]) for i in range(len(changes) + 1)] + [r.adjusted]
    span = max(running) - min(running)
    xs = [left + (right - left) * ((x - min(running)) / span if span else 0.5) for x in running]
    for i, name in enumerate(names):
        end = i == len(names) - 1
        color = tone(r.adjusted) if end else INK
        x, y = xs[i], p.y + 12.5
        p.write(LEFT + 6, y + 3, name, 8.5, color, BOLD)
        if i:
            p.line(xs[i - 1], y - 21, xs[i - 1], y, MUTED, 0.6)
        if i == 0 or end:
            p.c.setFillColor(color)
            p.c.circle(x, HEIGHT - y, 3.2, stroke=0, fill=1)
        else:
            amount = changes[i - 1]
            x0 = xs[i - 1]
            p.fill(min(x0, x), y - 4, abs(x - x0), 8, tone(amount))
            p.line(x, y - 4, x, y + 4, tone(amount), 0.8)
        if i:
            value = r.xva.total if end else changes[i - 1]
            p.write(
                RIGHT - 114,
                y + 3,
                number(value, 2, signed=True),
                8.5,
                tone(value),
                BOLD if end else REG,
                right=True,
                limit=87,
            )
        p.write(
            RIGHT - 6,
            y + 3,
            number(running[i], 2),
            8.5,
            color,
            BOLD if end else REG,
            right=True,
            limit=101,
        )
        p.y += 25
        p.line(LEFT, p.y, RIGHT, p.y)
    p.y += 16


def impact_bars(p: Paper, scenarios: Sequence[Impact]) -> None:
    """Rank the supplied bumps by absolute xVA change and plot around zero."""
    top = sorted(scenarios, key=lambda a: abs(a.xva.total), reverse=True)[:5]
    p.require(50 + 21 * len(top))
    p.heading("Largest xVA moves", "USD   /   changes from base")
    scale = max(abs(a.xva.total) for a in top) or 1
    half = 105.0
    center = RIGHT - 112 - half
    p.line(center, p.y, center, p.y + 21 * len(top), MUTED)
    for item in top:
        amount = item.xva.total
        width = amount * half / scale
        p.write(LEFT, p.y + 13.5, short_label(item.name, center - half - LEFT - 10, 8.4), 8.4)
        p.fill(center + min(width, 0), p.y + 6, abs(width), 9, tone(amount))
        p.write(
            RIGHT - 5,
            p.y + 13.5,
            number(amount, 2, signed=True),
            8.5,
            tone(amount),
            BOLD,
            right=True,
            limit=99,
        )
        p.y += 21
    p.y += 15
