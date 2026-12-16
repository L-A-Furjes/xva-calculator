"""In-memory Excel valuation report with numeric formula caches and linked schedules."""

from __future__ import annotations

import re
from collections.abc import Sequence
from io import BytesIO
from zipfile import ZipFile

from xlsxwriter import Workbook

from xva_core.deal import Deal
from xva_core.engine.results import COMPONENTS, Result
from xva_core.risk import Impact

from .excel_inputs import assumptions, credit, market, portfolio
from .excel_portfolio import adjustments, capital, exposure, positions
from .excel_scenarios import impacts, ticket
from .excel_style import (
    AMOUNT,
    BLUE,
    FONT,
    INK,
    INTEGER,
    MUTED,
    PRICE,
    RULE,
    RUST,
    TEAL,
    USD,
    Formula,
    Tab,
    money_width,
)
from .validation import validate_report


def _chart(tab: Tab, r: Result, chart_width: int) -> None:
    """A numeric x-axis preserves irregular coupon, close-out and settlement dates."""
    chart = tab.book.add_chart({"type": "scatter", "subtype": "straight"})
    last = 4 + len(r.profile.times)
    for col, (name, color, weight) in enumerate(
        (
            ("EPE", TEAL, 2.0),
            ("Signed ENE", RUST, 1.5),
            ("PFE 95%", BLUE, 1.5),
            ("PFE 99%", INK, 1.25),
        ),
        2,
    ):
        chart.add_series(
            {
                "name": name,
                "categories": ["Exposure", 5, 1, last, 1],
                "values": ["Exposure", 5, col, last, col],
                "line": {
                    "color": color,
                    "width": weight,
                    "dash_type": "dash" if col == 5 else "solid",
                },
                "marker": {"type": "none"},
            }
        )
    text = {"name": FONT, "size": 10, "color": MUTED}
    axis = {
        "num_font": text,
        "major_tick_mark": "none",
        "minor_tick_mark": "none",
        "label_position": "low",
        "line": {"color": RULE, "width": 0.75},
    }
    end = float(r.profile.times[-1])
    chart.set_x_axis(
        {
            **axis,
            "name": "Years from valuation",
            "name_font": text,
            "min": 0,
            "max": end,
            "num_format": "0.0" if end >= 1 else "0.0000",
            "major_gridlines": {"visible": False},
        }
    )
    chart.set_y_axis(
        {
            **axis,
            "num_format": '#,##0;(#,##0);"-"',
            "major_gridlines": {"visible": True, "line": {"color": "#F2F2F2", "width": 0.5}},
        }
    )
    chart.set_chartarea({"border": {"none": True}, "fill": {"color": "#FFFFFF"}})
    chart.set_legend({"position": "bottom", "font": text})
    chart.set_size({"width": chart_width, "height": 260})
    tab.sheet.insert_chart(
        "B12",
        chart,
        {
            "y_offset": 6,
            "description": "Signed expected exposures and potential future exposure in USD.",
        },
    )


def _summary(tab: Tab, r: Result, w: int, extras: list[str]) -> None:
    sets = 6 + len(r.sets)
    pos = 6 + len(r.book.trades)
    stats = 10 + len(r.profile.times)
    tab.sheet.set_tab_color(TEAL)
    tab.header(
        5,
        (
            "Trades",
            "Counterparties",
            "Agreements",
            "Notional",
            "Clean PV",
            "Total xVA",
            "Adjusted PV",
            "SA-CCR EAD",
        ),
    )
    tab.row(
        6,
        (
            len(r.book.trades),
            len(r.names),
            len(r.sets),
            Formula(f"Positions!G{pos}", r.notional),
            Formula(f"Adjustments!C{sets + 11}", r.clean),
            Formula(f"Adjustments!I{sets}", r.xva.total),
            Formula(f"Adjustments!C{sets + 13}", r.adjusted),
            Formula(f"'SA-CCR'!M{sets}", r.ead),
        ),
        (INTEGER,) * 3 + (USD,) * 5,
        total=True,
    )
    tab.header(8, (*COMPONENTS, "xVA SE", "xVA 95% low", "xVA 95% high"))
    components = tuple(
        Formula(f"Adjustments!{col}{sets}", v)
        for col, v in zip("DEFGH", r.xva.items().values(), strict=True)
    )
    tab.row(
        9, (*components, r.uncertainty.se, r.uncertainty.lower, r.uncertainty.upper), (USD,) * 8
    )

    tab.section(11, "Exposure profile and credit cost in USD")
    # Helvetica Neue 11 pt Normal uses six pixels per digit plus five pixels of padding.
    _chart(tab, r, 5 * (w * 6 + 5) - 16)
    tab.row(12, ("Exposure", None, None), col=6, total=True)
    tab.row(18, ("Credit adjustment", None, None), col=6, total=True)
    for row, name, link, value in (
        (13, "Mean EPE", f"Exposure!B{stats}", r.profile.average),
        (14, "Peak PFE 95%", f"Exposure!C{stats}", r.profile.peak),
        (15, "Peak at (yr)", f"Exposure!D{stats}", r.profile.peak_time),
        (16, "Peak PFE 99%", f"Exposure!E{stats}", float(r.profile.pfe99.max())),
        (19, "Solo CVA", f"Adjustments!C{sets + 4}", r.gross_cva),
        (20, "Netting effect", f"Adjustments!C{sets + 5}", r.netting_benefit),
        (21, "Margin effect", f"Adjustments!C{sets + 7}", r.collateral_benefit),
        (22, "Portfolio CVA", f"Adjustments!C{sets + 8}", r.xva.cva),
    ):
        tab.row(
            row,
            (name, None, Formula(link, value)),
            (None, None, PRICE if row == 15 else USD),
            col=6,
            indent=row in (15, 20, 21),
            total=row == 22,
        )
    for i, (name, endpoint) in enumerate(
        (("CVA 95% low", r.cva_uncertainty.lower), ("CVA 95% high", r.cva_uncertainty.upper)), 24
    ):
        tab.row(i, (name, None, endpoint), (None, None, AMOUNT), col=6)

    tab.section(27, "Run record")
    tab.sheet.set_row(27, 6)
    tab.header(
        29,
        (
            "Paths",
            "Pairs",
            "Seed",
            "Intervals / yr",
            "Report dates",
            "Batches",
            "Horizon (yr)",
            "Grid ID",
        ),
    )
    inputs = (
        r.settings.paths,
        r.settings.paths // 2,
        r.settings.seed,
        r.settings.steps_per_year,
        len(r.grid.nodes),
        r.batches,
        float(r.profile.times[-1]),
    )
    links = tuple(Formula(f"Assumptions!C{i}", v) for i, v in enumerate(inputs, 6))
    tab.row(30, (*links, r.run_id), (INTEGER,) * 6 + (PRICE, "@"))
    tab.note(
        32,
        "Bank perspective in USD. Parentheses denote negative amounts. The 95% intervals cover Monte Carlo sampling error only.",
    )
    tab.note(
        33,
        "Additional analysis included  /  " + "  /  ".join(extras)
        if extras
        else "The report covers the base portfolio. Run ticket or risk analysis to include those comparisons.",
    )
    tab.note(
        34,
        "This research model uses synthetic market data. See Assumptions for the pricing conventions and limitations.",
    )


def _finish(stream: BytesIO, portfolio_part: str, precise: dict[bytes, bytes]) -> bytes:
    """Apply workbook settings that have no XlsxWriter option.

    Only the writer's own trusted output enters here. Set an exact 14 pt row
    height after the writer's pixel rounding and make print defaults explicit.
    Preserve the final digit of raw portfolio inputs if the writer rounded it.
    Formula caches and chart relationships stay intact.
    """
    output = BytesIO()
    with ZipFile(stream) as source, ZipFile(output, "w") as dest:
        for part in source.infolist():
            data = source.read(part)
            if part.filename == "xl/workbook.xml":
                data = data.replace(
                    b"<calcPr ", b'<calcPr iterate="1" iterateCount="100" iterateDelta="0.001" ', 1
                )
                data = re.sub(rb'(<definedName name="_xlnm.Print_[^>]+>)(\w+)!', rb"\1'\2'!", data)
            elif part.filename.startswith("xl/worksheets/sheet"):
                data = data.replace(b'defaultRowHeight="14.25"', b'defaultRowHeight="14"')
                data = data.replace(b' ht="14.25"', b' ht="14"')
                if b"fitToWidth=" not in data:
                    data = data.replace(b"<pageSetup ", b'<pageSetup fitToWidth="1" ', 1)
                if part.filename == portfolio_part and precise:
                    data = re.sub(
                        rb'(<c r="([A-Z]+\d+)"[^>]*><v>)([^<]+)',
                        lambda m: m[1] + precise.get(m[2], m[3]),
                        data,
                    )
            elif part.filename == "xl/theme/theme1.xml":
                for face in ("Cambria", "Calibri"):
                    data = data.replace(
                        f'<a:latin typeface="{face}"'.encode(),
                        f'<a:latin typeface="{FONT}"'.encode(),
                    )
            dest.writestr(part, data)
    return output.getvalue()


def excel_report(
    result: Result,
    deal: Deal | None = None,
    stresses: Sequence[Impact] = (),
    sensitivities: Sequence[Impact] = (),
) -> bytes:
    """Export a synthetic-market valuation. Reimport Portfolio with header_row=5.

    Model outputs are frozen from the completed run. Formulas calculate the
    reconciliation, totals and scenario changes without rerunning Monte Carlo.
    """
    validate_report(result, deal, stresses, sensitivities, format_name="Excel")
    stream = BytesIO()
    with Workbook(
        stream,
        {
            "in_memory": True,
            "strings_to_formulas": False,
            "strings_to_urls": False,
            "default_format_properties": {"font_name": FONT, "font_size": 11, "valign": "vcenter"},
            "default_column_width": 56,
        },
    ) as book:
        book.set_calc_mode("auto_except_tables")
        book.set_properties(
            {
                "title": "Portfolio valuation and counterparty risk",
                "author": "xVA",
                "subject": result.market.source,
            }
        )
        w = max(21, money_width(result))
        summary = Tab(
            book,
            result,
            "Summary",
            f"Portfolio valuation   /   {result.book.name}",
            [w] * 8,
            freeze=0,
        )
        adjustments(book, result)
        positions(book, result)
        exposure(book, result)
        capital(book, result)
        extras = []
        if deal:
            ticket(book, result, deal)
            extras.append("Incremental pricing")
        for name, items in (("Stress", stresses), ("Sensitivities", sensitivities)):
            if items:
                impacts(book, result, name, items)
                extras.append(f"{name} ({len(items)})")
        assumptions(book, result)
        market(book, result)
        credit(book, result)
        precise = portfolio(book, result)
        portfolio_part = f"xl/worksheets/sheet{len(book.worksheets())}.xml"
        _summary(summary, result, w, extras)
    return _finish(stream, portfolio_part, precise)
