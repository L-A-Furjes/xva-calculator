"""Common-scenario incremental pricing, stresses and sensitivity results."""

from __future__ import annotations

from collections.abc import Sequence
from textwrap import wrap

from xlsxwriter import Workbook

from xva_core.deal import Deal
from xva_core.engine.results import COMPONENTS, Result
from xva_core.risk import Impact

from .excel_style import (
    AMOUNT,
    BPS,
    INTEGER,
    PERCENT,
    PRICE,
    RATE,
    USD,
    YEARS,
    Formula,
    Tab,
    money_width,
    width,
)


def ticket(book: Workbook, result: Result, deal: Deal) -> None:
    trade = deal.trade
    base = deal.before.book
    csa = base.agreement(trade.netting_set).csa
    credit = dict(base.credits)[trade.counterparty]
    fixed = trade.product != "FX"
    option = trade.product == "SWPT"
    strike = RATE if fixed else PRICE
    w = max(money_width(result), money_width(deal.after))
    tab = Tab(
        book,
        result,
        "Ticket",
        "Incremental valuation and indicative break-even quote",
        [width([trade.id, trade.counterparty], 27), width([trade.netting_set], w), *([w] * 6)],
        freeze=0,
    )
    tab.header(
        5,
        (
            "Trade ID",
            "Product",
            "Bank side",
            "Direction",
            "Currency",
            "Notional",
            "Strike",
            "Term (yr)",
        ),
    )
    tab.row(
        6,
        (
            trade.id,
            trade.product,
            trade.side,
            trade.direction,
            trade.currency,
            trade.notional,
            trade.strike,
            trade.maturity,
        ),
        (None, None, None, "+0;-0;0", "@", AMOUNT, strike, YEARS),
    )
    tab.header(
        8,
        (
            "Counterparty",
            "Netting set",
            "Start (yr)",
            "Period (yr)",
            "Calls (days)",
            "MPOR (days)",
            "CDS shift (bp)",
            "Recovery",
        ),
    )
    tab.row(
        9,
        (
            trade.counterparty,
            trade.netting_set,
            trade.start,
            trade.frequency if fixed else None,
            csa.frequency_days if csa.margined else None,
            csa.mpor_days if csa.margined else None,
            credit.spread_bp,
            credit.recovery,
        ),
        (None, None, YEARS, YEARS, INTEGER, INTEGER, BPS, PERCENT),
    )
    tab.header(11, ("Collateral", "Threshold", "MTA", "IM per side", "Grid ID"))
    tab.row(
        12,
        (
            "Two-way VM" if csa.margined else "Unsecured",
            csa.threshold,
            csa.mta,
            csa.im,
            deal.before.run_id,
        ),
        (None, USD, USD, USD, "@"),
    )
    tab.section(14, "Common scenarios in USD", end=6)
    tab.sheet.set_row(14, 6)
    tab.header(16, ("Measure", "Before", "After", "Increment", "Standalone", "Set effect"))
    before, after, alone = deal.before, deal.after, deal.standalone
    fmt = (None, USD, USD, USD, USD, USD)
    tab.row(
        17,
        ("Clean PV", before.clean, after.clean, Formula("F17", deal.clean), alone.clean, None),
        fmt,
    )
    for i, key in enumerate(COMPONENTS, 18):
        delta = deal.delta.items()[key]
        solo = alone.xva.items()[key]
        tab.row(
            i,
            (
                key,
                before.xva.items()[key],
                after.xva.items()[key],
                Formula(f"D{i}-C{i}", delta),
                solo,
                Formula(f"E{i}-F{i}", delta - solo),
            ),
            (None,) + (AMOUNT,) * 5,
            indent=True,
        )
    totals = (before.xva.total, after.xva.total, deal.delta.total, alone.xva.total, deal.benefit)
    costs = tuple(
        Formula(f"SUM({col}18:{col}22)", x) for col, x in zip("CDEFG", totals, strict=True)
    )
    tab.row(23, ("Total xVA", *costs), fmt, total=True)
    adjusted = (before.adjusted, after.adjusted, deal.adjusted, alone.adjusted)
    prices = tuple(
        Formula(f"SUM({col}17,{col}23)", x) for col, x in zip("CDEF", adjusted, strict=True)
    )
    tab.row(24, ("Adjusted PV", *prices), fmt[:5], total=True)
    rows = (
        ("Unsecured CVA", before.unsecured_cva, after.unsecured_cva, alone.unsecured_cva),
        ("Peak PFE 95%", before.profile.peak, after.profile.peak, alone.profile.peak),
        ("SA-CCR EAD", before.ead, after.ead, alone.ead),
    )
    for i, (name, old, new, solo) in enumerate(rows, 25):
        benefit = Formula("E25-F25", deal.netting_benefit) if i == 25 else None
        tab.row(i, (name, old, new, Formula(f"D{i}-C{i}", new - old), solo, benefit), fmt)

    tab.header(
        29,
        (
            "Fair premium" if option else "Fair strike",
            f"USD per {'bp' if fixed else 'pip'}",
            f"Shift ({deal.unit})",
            "Quote",
            "xVA SE",
            "95% low",
            "95% high",
        ),
    )
    u = deal.uncertainty
    tab.row(
        30,
        (
            deal.fair,
            deal.pv01,
            Formula("E6*E23/C30", deal.shift),
            Formula("B30+D30/10000", deal.quote),
            u.se,
            u.lower,
            u.upper,
        ),
        (strike, USD, BPS, strike, USD, USD, USD),
        total=True,
    )
    tab.note(
        32,
        "Set effect is the incremental adjustment less the standalone amount. The unsecured CVA effect isolates legal netting.",
    )
    tab.note(
        33,
        (
            "Premiums are shares of notional settled today. "
            if option
            else "The quote holds incremental xVA fixed at the ticket strike. "
        )
        + "The confidence interval applies to incremental xVA in USD.",
    )
    tab.note(
        34,
        "All three books use one event grid. A new maturity or margin schedule can change the grid and the before value.",
    )
    if base.agreements != result.book.agreements or base.credits != result.book.credits:
        tab.note(
            35,
            "The ticket comparison uses revised agreement or credit terms throughout. The candidate's terms appear above.",
        )


def impacts(book: Workbook, result: Result, name: str, items: Sequence[Impact]) -> None:
    title = (
        "Stress changes in USD"
        if name == "Stress"
        else "Finite changes in USD for each stated bump"
    )
    w = money_width(result)
    tab = Tab(book, result, name, title, [36, 34, *([w] * 10)])
    tab.header(
        5,
        (
            "Scenario",
            "Shock",
            "Clean PV",
            *COMPONENTS,
            "Total xVA",
            "Adjusted PV",
            "Peak PFE 95%",
            "EAD",
        ),
    )
    for i, item in enumerate(items, 6):
        lines = max(len(wrap(item.name, 27)), len(wrap(item.unit, 30)))
        if lines > 1:
            tab.sheet.set_row(i - 1, 15 * lines)
        fmt = USD if i == 6 else AMOUNT
        tab.row(
            i,
            (
                item.name,
                item.unit,
                item.clean,
                *item.xva.items().values(),
                Formula(f"SUM(E{i}:I{i})", item.xva.total),
                Formula(f"SUM(D{i},J{i})", item.adjusted),
                item.peak,
                item.ead,
            ),
            (None, None) + (fmt,) * 10,
            wrap_text=lines > 1,
        )
    end = len(items) + 5
    tab.filter(end)
    tab.note(
        end + 2,
        "All amounts are changes from the base run using common random numbers. Each row represents a separate scenario.",
    )
    tab.note(
        end + 3,
        "The peak change compares each run's own maximum. A basis point is 0.01 percentage points (pp).",
    )
