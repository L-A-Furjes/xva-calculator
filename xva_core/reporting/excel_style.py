"""Shared spreadsheet layout and typed cells. Row numbers follow Excel."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Any

from xlsxwriter import Workbook
from xlsxwriter.format import Format
from xlsxwriter.utility import xl_col_to_name
from xlsxwriter.worksheet import Worksheet

from xva_core.engine.results import Result

FONT = "Helvetica Neue"
INK = "#10212B"
TEAL = "#087B70"
PALE = "#E6F3F0"
MUTED = "#49626C"
RULE = "#BDD3D2"
INPUT = "#1648A5"
BLUE = "#375F85"
RUST = "#AB4D35"

AMOUNT = '#,##0.00;(#,##0.00);"-"'
USD = '"$"#,##0.00;("$"#,##0.00);"-"'
PERCENT = "0.00%;(0.00%);0.00%"
RATE = "0.0000%;(0.0000%);0.0000%"
BPS = "0.000;(0.000);0.000"
PRICE = "0.000000;(0.000000);0.000000"
YEARS = "0.0000;(0.0000);0.0000"
INTEGER = "#,##0;(#,##0);0"
DATE = "yyyy-mm-dd"


@dataclass(frozen=True)
class Formula:
    """Trusted expression without '=' plus the full-precision result for readers."""

    expression: str
    value: float


Cell = str | float | Formula | None


def subtotal(column: str, total_row: int, value: float) -> Formula:
    return Formula(f"SUM({column}6:{column}{total_row - 1})", value)


def width(strings: Iterable[str], minimum: int) -> int:
    """Leave room for wider glyphs in user-provided identifiers."""
    return max(minimum, max((len(s) * 5 // 4 + 4 for s in strings), default=0))


def money_width(result: Result) -> int:
    return max(19, len(f"{max(abs(result.clean), result.notional, result.ead):,.2f}") + 5)


class Tab:
    """An unmerged table with a print header, optional row keys and reusable styles."""

    def __init__(
        self,
        book: Workbook,
        result: Result,
        name: str,
        title: str,
        widths: Sequence[int],
        *,
        freeze: int = 2,
        raw: bool = False,
    ) -> None:
        self.book = book
        self.sheet: Worksheet = book.add_worksheet(name)
        self._formats: dict[tuple[tuple[str, Any], ...], Format] = {}
        self.raw = raw
        self.summary = name == "Summary"
        cols = list(widths) if raw else [2, *widths]
        self.last = len(cols) - 1
        ws = self.sheet
        ws.hide_gridlines(2)
        ws.set_landscape()
        ws.set_paper(9)  # A4
        ws.set_margins(0.25, 0.25, 0.25, 0.25)
        ws.fit_to_pages(1, 0)
        ws.set_default_row(14)
        ws.set_row(1, 21)
        ws.set_row(3, 7)
        if freeze:
            ws.freeze_panes(5, freeze)
            if not raw:
                ws.repeat_rows(0, 4)
        if raw:
            # Exclude the machine-readable duplicate of the book from the print packet.
            ws.print_area("A1:A1")
        for i, size in enumerate(cols):
            ws.set_column(i, i, size)
        title_format = self.fmt(font_size=14, bold=True, bottom=1, bottom_color=RULE)
        ws.write_string("B2", title, title_format)
        for col in range(2, self.last + 1):
            ws.write_blank(1, col, None, title_format)
        ws.write_string("B3", name, self.fmt(bold=True, font_color=TEAL))
        if not raw:
            ws.write_datetime(
                "C3",
                date.fromisoformat(result.market.as_of),
                self.fmt(align="center", num_format=DATE, font_color=MUTED),
            )
            ws.write_string("D3", result.market.source, self.fmt(font_color=MUTED))

    def fmt(self, **style: Any) -> Format:
        key = tuple(style.items())
        if key not in self._formats:
            self._formats[key] = self.book.add_format(
                {
                    "font_name": FONT,
                    "font_size": 10,
                    "font_color": INK,
                    "valign": "vcenter",
                    **style,
                }
            )
        return self._formats[key]

    def header(self, row: int, labels: Sequence[str], *, col: int = 1) -> None:
        fmt = self.fmt(align="center", bold=True, bg_color="#F2F2F2")
        for i, label in enumerate(labels, col):
            self.sheet.write_string(row - 1, i, label, fmt)

    def section(self, row: int, title: str, *, end: int | None = None) -> None:
        self.sheet.write_string(row - 1, 0, "x", self.fmt(font_color=RULE))
        fmt = self.fmt(bg_color=INK, bold=True, font_color="#FFFFFF")
        self.sheet.write_string(row - 1, 1, title, fmt)
        for col in range(2, (end or self.last) + 1):
            self.sheet.write_blank(row - 1, col, None, fmt)

    def note(self, row: int, text: str, col: int = 1) -> None:
        self.sheet.write_string(row - 1, col, text, self.fmt(italic=True, font_color=MUTED))

    def row(
        self,
        row: int,
        values: Sequence[Cell],
        formats: Sequence[str | None] = (),
        *,
        col: int = 1,
        total: bool = False,
        indent: bool = False,
        wrap_text: bool = False,
    ) -> None:
        """Write literals explicitly. Untrusted text can never become formulas or URLs."""
        if formats and len(values) != len(formats):
            raise ValueError(f"Incorrect report layout at row {row}.")
        for j, data in enumerate(values):
            r, c = row - 1, col + j
            style: dict[str, Any] = {}
            if total:
                style.update(bold=True, bg_color=PALE, top=1, top_color=RULE)
            elif self.raw:
                style.update(font_color=INPUT, bg_color="#FFFAE9")
            if indent and j == 0:
                style["indent"] = 1
            if formats and formats[j]:
                style.update(num_format=formats[j], align="right")
            if isinstance(data, Formula):
                if not isfinite(data.value):
                    raise ValueError("A calculated amount is outside the numerical range.")
                if not self.summary:
                    style["font_color"] = "#008040" if "!" in data.expression else "#000000"
                self.sheet.write_formula(
                    r, c, "=" + data.expression, self.fmt(**style), float(data.value)
                )
            elif data is None:
                self.sheet.write_blank(r, c, None, self.fmt(**style))
            elif isinstance(data, str):
                if wrap_text:
                    style["text_wrap"] = True
                status = self.sheet.write_string(r, c, data, self.fmt(**style))
                if status:
                    raise ValueError("An Excel report field exceeds the available space.")
            elif isinstance(data, bool):
                self.sheet.write_boolean(r, c, data, self.fmt(**style, align="center"))
            elif isfinite(data):
                self.sheet.write_number(r, c, data, self.fmt(**style))
            else:
                raise ValueError("A report amount is outside the numerical range.")

    def filter(self, end: int) -> None:
        self.sheet.autofilter(4, 0 if self.raw else 1, end - 1, self.last)

    def total(self, row: int, values: dict[str, float]) -> None:
        cells: list[Cell] = ["Total"]
        for i in range(2, self.last + 1):
            column = xl_col_to_name(i)
            cells.append(subtotal(column, row, values[column]) if column in values else None)
        self.row(row, cells, (None, *([USD] * (len(cells) - 1))), total=True)
