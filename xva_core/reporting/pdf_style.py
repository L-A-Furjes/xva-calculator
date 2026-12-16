"""Small print system shared by the vector report pages. Coordinates start at the top."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from functools import cache
from io import BytesIO
from math import isfinite
from pathlib import Path

import reportlab
from reportlab.lib.colors import Color, HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from xva_core.domain import Trade
from xva_core.engine.results import Result

WIDTH, HEIGHT = A4
LEFT = 38.0
RIGHT = WIDTH - LEFT
BODY = RIGHT - LEFT
BOTTOM = HEIGHT - 67

INK = HexColor("#10212B")
BODY_TEXT = HexColor("#334A55")
MUTED = HexColor("#546975")
RULE = HexColor("#CFDADF")
PALE = HexColor("#F0F5F6")
PALE_TEAL = HexColor("#ABE1D7")
TEAL = HexColor("#087B70")
BLUE = HexColor("#38679D")
RUST = HexColor("#B44442")
REG, BOLD = "xVA-Vera", "xVA-Vera-Bold"


@cache
def _glyphs() -> frozenset[int]:
    """Embed the open-licensed faces bundled with ReportLab, even on a headless server."""
    directory = Path(reportlab.__file__).parent / "fonts"
    fonts = (TTFont(REG, str(directory / "Vera.ttf")), TTFont(BOLD, str(directory / "VeraBd.ttf")))
    for font in fonts:
        pdfmetrics.registerFont(font)
    return frozenset(fonts[0].face.charToGlyph).intersection(fonts[1].face.charToGlyph)


def _text(s: str) -> str:
    if s.isascii() and s.isprintable():
        return s
    available = _glyphs()
    return "".join(c if ord(c) in available else f"[U+{ord(c):04X}]" for c in s)


def measure(s: str, size: float, font: str = REG) -> float:
    return float(pdfmetrics.stringWidth(_text(s), font, size))


def short_label(s: str, width: float, size: float) -> str:
    """Keep both ends of a summary label. The detailed table retains the full name."""
    if measure(s, size) <= width:
        return s
    half = (width - measure("…", size)) / 2
    first, last = "", ""
    for c in s:
        if measure(first + c, size) > half:
            break
        first += c
    for c in reversed(s):
        if measure(c + last, size) > half:
            break
        last = c + last
    return first + "…" + last


def _wrap(s: str, width: float, size: float, font: str = REG) -> list[str]:
    """Wrap words and long indivisible labels without dropping identifiers."""
    lines: list[str] = []
    current = ""
    for word in _text(s).split():
        combined = f"{current} {word}" if current else word
        if measure(combined, size, font) <= width:
            current = combined
            continue
        if current:
            lines.append(current)
        current = ""
        for char in word:
            if current and measure(current + char, size, font) > width:
                lines.append(current)
                current = ""
            current += char
    if current:
        lines.append(current)
    return lines


def number(value: float, decimals: int = 0, *, signed: bool = False) -> str:
    if not isfinite(value):
        raise ValueError("Report amounts must be finite.")
    if not decimals and 0 < abs(value) < 1:
        decimals = 2
    if round(abs(value), decimals) == 0:
        value = 0.0
    prefix = "−" if value < 0 else "+" if signed and value > 0 else ""
    if abs(value) >= 1e16:
        return prefix + f"{abs(value):.{max(3, decimals)}e}"
    if abs(value) >= 1e12:
        return prefix + f"{abs(value) / 1e12:,.4f}tn"
    return prefix + f"{abs(value):,.{decimals}f}"


def pct(value: float, decimals: int = 2) -> str:
    return number(value * 100, decimals) + "%"


def term(years: float) -> str:
    if not years:
        return "Today"
    months = round(years * 12)
    if abs(years * 12 - months) < 1e-6 and months > 0:
        y, m = divmod(months, 12)
        return " ".join(x for x in (f"{y}Y" if y else "", f"{m}M" if m else "") if x)
    if months and abs(months / 12 - years - 1 / 250) < 1e-9:
        return term(months / 12) + " − 1d"
    return f"{years:.4g}Y"


def life(trade: Trade) -> str:
    """Time to maturity, or expiry into swap tenor as a swaption is quoted."""
    if trade.product == "SWPT":
        return f"{term(trade.start)} × {term(trade.maturity - trade.start)}"
    return term(trade.maturity)


def tone(value: float) -> Color:
    return RUST if value < -0.005 else TEAL if value > 0.005 else INK


@dataclass(frozen=True)
class Cell:
    value: str
    detail: str = ""
    color: Color = INK
    bold: bool = False


@dataclass(frozen=True)
class Metric:
    label: str
    value: str
    detail: str = ""
    color: Color = INK


def _pagination(heights: list[float], room: float, reserve: float) -> tuple[set[int], float]:
    """Keep table notes with their final row, and balance continuation pages."""
    heights = [*heights[:-1], heights[-1] + reserve]

    def fit(padding: float) -> tuple[list[int], list[float]]:
        breaks = [0]
        space = [room]
        for i, height in enumerate(heights):
            if height + padding > space[-1]:
                breaks.append(i)
                # Continuations use a single line of context and a repeated header.
                space.append(BOTTOM - 145 - 43)
            space[-1] -= height + padding
        return breaks, space

    # Reduce white space before breaking a table, keeping the font size fixed.
    padding = min((10.0, 8.5, 7.0), key=lambda x: len(fit(x)[0]))
    breaks, space = fit(padding)
    for i in reversed(range(1, len(breaks))):
        while breaks[i] > breaks[i - 1]:
            cost = heights[breaks[i] - 1] + padding
            if cost > space[i] or space[i] - space[i - 1] <= cost:
                break
            breaks[i] -= 1
            space[i] -= cost
            space[i - 1] += cost
    return set(breaks[1:]), padding


class Paper:
    """One in-memory report with reusable tables, page furniture and continuation logic."""

    def __init__(self, result: Result) -> None:
        _glyphs()
        self.buffer = BytesIO()
        self.c = Canvas(self.buffer, pagesize=A4, pageCompression=1, initialFontName=REG, lang="en")
        self.c.setCreator("xVA | Counterparty Risk & Pricing")
        self.c.setAuthor("Lucas-Aleksander Fürjes")
        self.c.setTitle("xVA | Counterparty risk report")
        self.c.setSubject("Independent research • Synthetic Demo • USD")
        self.r = result
        self.title = ""
        self.section = ""
        self.y = 0.0
        self.index = 0

    def write(
        self,
        x: float,
        y: float,
        text: str,
        size: float = 9,
        color: Color = INK,
        font: str = REG,
        *,
        right: bool = False,
        limit: float | None = None,
    ) -> None:
        """Draw a line against a top-based baseline. Fit amounts to their column."""
        clean = _text(text)
        if limit is not None:
            size *= min(1.0, limit / max(0.01, measure(clean, size, font)))
        self.c.setFillColor(color)
        self.c.setFont(font, size)
        draw = self.c.drawRightString if right else self.c.drawString
        draw(x, HEIGHT - y, clean)

    def line(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: Color = RULE,
        weight: float = 0.55,
    ) -> None:
        self.c.setStrokeColor(color)
        self.c.setLineWidth(weight)
        self.c.line(x0, HEIGHT - y0, x1, HEIGHT - y1)

    def fill(self, x: float, y: float, width: float, height: float, color: Color) -> None:
        self.c.setFillColor(color)
        self.c.rect(x, HEIGHT - y - height, width, height, stroke=0, fill=1)

    def _mark(self) -> None:
        # Draw the same four paths as the application mark using print colours.
        for color, vertices in (
            (TEAL, ((1, 29), (22, 3), (30, 3), (9, 29))),
            (INK, ((1, 3), (9, 3), (14.2, 9.45), (10.2, 14.4))),
            (BLUE, ((16.8, 22.55), (20.8, 17.6), (30, 29), (22, 29))),
            (TEAL, ((29, 12), (33, 7), (36, 7), (32, 12))),
        ):
            path = self.c.beginPath()
            for i, (x, y) in enumerate(vertices):
                command = path.moveTo if i == 0 else path.lineTo
                command(LEFT + x * 0.65, HEIGHT - 23 - y * 0.65)
            path.close()
            self.c.setFillColor(color)
            self.c.drawPath(path, fill=1, stroke=0)

    def page(self, section: str, title: str, deck: str, *, continued: bool = False) -> None:
        if self.index:
            self.c.showPage()
        self.section, self.title = section, title
        self.index += 1
        if not continued:
            dest = f"section-{self.index}"
            self.c.bookmarkPage(dest)
            self.c.addOutlineEntry(title, dest)
        self._mark()
        self.write(LEFT + 27, 39.5, "xVA", 15.5, INK, BOLD)
        self.line(LEFT + 72, 27, LEFT + 72, 41)
        self.write(LEFT + 82, 37.5, "Counterparty Risk & Pricing", 8.5, MUTED)
        as_of = date.fromisoformat(self.r.market.as_of)
        month = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[as_of.month - 1]
        stamp = f"{as_of.day:02} {month} {as_of.year}"
        self.write(
            RIGHT, 37.5, f"{self.r.market.source}    /    {stamp}    /    USD", 8.6, INK, right=True
        )
        self.line(LEFT, 53, RIGHT, 53, INK, 0.8)

        self.line(LEFT, HEIGHT - 51, RIGHT, HEIGHT - 51, RULE)
        self.write(
            LEFT, HEIGHT - 32, "Lucas-Aleksander Fürjes   /   Independent project", 7.7, MUTED
        )
        self.write(RIGHT - 65, HEIGHT - 32, f"Base grid   {self.r.run_id}", 7.7, MUTED, right=True)
        self.write(RIGHT - 23, HEIGHT - 32, f"{self.index:02}", 8, INK, BOLD, right=True)
        self.c.doForm("totalPages")
        self.write(
            LEFT, 75, section.upper() + ("   /   CONTINUED" if continued else ""), 8.2, TEAL, BOLD
        )
        self.write(LEFT, 106, title, 23.5, INK, BOLD)
        self.y = 116
        self.note(deck, size=9.0, gap=15)

    def require(self, height: float) -> None:
        if self.y + height > BOTTOM:
            self._continue()

    def _continue(self) -> None:
        deck = (
            f"USD reporting   /   {self.r.settings.paths:,} paths   /   Seed {self.r.settings.seed}"
        )
        self.page(self.section, self.title, deck, continued=True)

    def heading(self, text: str, meta: str = "") -> None:
        self.write(LEFT, self.y + 11, text, 11.6, INK, BOLD)
        self.write(
            RIGHT,
            self.y + 10,
            meta,
            8,
            MUTED,
            right=True,
            limit=BODY - measure(text, 11.6, BOLD) - 16,
        )
        self.y += 22

    def note(
        self, text: str, *, size: float = 8.4, gap: float = 12.0, color: Color = MUTED
    ) -> None:
        lines = _wrap(text, BODY, size)
        leading = size * 1.48
        self.require(leading * len(lines))
        for line in lines:
            self.write(LEFT, self.y + size, line, size, color)
            self.y += leading
        self.y += gap

    def metrics(self, values: Sequence[Metric], *, hero: bool = False) -> None:
        """A single aligned strip with tabular figures and a clear first priority."""
        details = any(v.detail for v in values)
        height = (62 if hero else 48) + (15 if details else 0)
        self.require(height)
        if hero:
            self.fill(LEFT, self.y, BODY, height, PALE)
        x = LEFT
        extra = 0.28 if hero else 0
        for i, m in enumerate(values):
            w = BODY * (1 + (0 if i else extra)) / (len(values) + extra)
            pad = 12 if hero or i else 0
            if i:
                self.line(x, self.y + 9, x, self.y + height - 9)
            cap = w - pad - 9
            self.write(x + pad, self.y + 18, m.label.upper(), 7.5, MUTED, BOLD, limit=cap)
            size = (21 if not i else 16.4) if hero else 13.5
            self.write(
                x + pad, self.y + (47 if hero else 38), m.value, size, m.color, BOLD, limit=cap
            )
            if m.detail:
                self.write(x + pad, self.y + height - 10, m.detail, 8, MUTED, limit=cap)
            x += w
        if not hero:
            self.line(LEFT, self.y + height, RIGHT, self.y + height)
        self.y += height + 15

    def table(
        self,
        title: str,
        columns: Sequence[tuple[str, float]],
        rows: Sequence[Sequence[str | Cell]],
        *,
        left: int = 1,
        meta: str = "",
        size: float = 8.1,
        gap: float = 15,
        leading: float = 10.8,
        reserve: float = 0,
    ) -> None:
        """Keep individual rows together and repeat the header after every page break."""
        if not rows:
            return
        total = sum(weight for _, weight in columns)
        widths = [BODY * weight / total for _, weight in columns]
        pad = 5.0

        def header() -> None:
            self.heading(title, meta)
            self.fill(LEFT, self.y, BODY, 21, PALE)
            x = LEFT
            for i, ((label, _), w) in enumerate(zip(columns, widths, strict=True)):
                right = i >= left
                self.write(
                    x + (w - pad if right else pad),
                    self.y + 13.4,
                    label,
                    7.5,
                    BODY_TEXT,
                    BOLD,
                    right=right,
                    limit=w - pad * 2,
                )
                x += w
            self.y += 21

        layouts, heights = [], []
        for row in rows:
            cells = []
            lines = 1
            for i, (source, w) in enumerate(zip(row, widths, strict=True)):
                cell = source if isinstance(source, Cell) else Cell(source)
                font = BOLD if cell.bold else REG
                main = _wrap(cell.value, w - 2 * pad, size, font) if i < left else [cell.value]
                sub = _wrap(cell.detail, w - 2 * pad, size - 0.3) if cell.detail else []
                cells.append((cell, font, main, sub))
                lines = max(lines, len(main) + len(sub))
            heights.append(leading * lines)
            layouts.append(cells)
        breaks, padding = _pagination(heights, BOTTOM - self.y - 43, reserve + gap)
        for idx, cells in enumerate(layouts):
            if idx in breaks:
                self._continue()
            if idx in breaks or idx == 0:
                header()
            x = LEFT
            for i, ((cell, font, main, sub), w) in enumerate(zip(cells, widths, strict=True)):
                right = i >= left
                anchor = x + w - pad if right else x + pad
                baseline = self.y + padding / 2 + 0.5 + size * 0.9
                for text in main:
                    self.write(
                        anchor,
                        baseline,
                        text,
                        size,
                        cell.color,
                        font,
                        right=right,
                        limit=w - 2 * pad,
                    )
                    baseline += leading
                for text in sub:
                    self.write(
                        anchor, baseline, text, size - 0.3, MUTED, right=right, limit=w - 2 * pad
                    )
                    baseline += leading
                x += w
            self.y += heights[idx] + padding
            self.line(LEFT, self.y, RIGHT, self.y)
        self.y += gap

    def finish(self) -> bytes:
        # ReportLab resolves this form after the last page, so pagination needs one pass.
        self.c.showPage()
        self.c.beginForm("totalPages")
        self.write(RIGHT, HEIGHT - 32, f"/ {self.index:02}", 8, MUTED, right=True)
        self.c.endForm()
        self.c.save()
        return self.buffer.getvalue()
