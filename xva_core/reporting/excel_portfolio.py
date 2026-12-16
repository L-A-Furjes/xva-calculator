"""Portfolio, agreement, exposure and regulatory schedules."""

from __future__ import annotations

from math import fsum

from xlsxwriter import Workbook

from xva_core.engine.results import COMPONENTS, Result

from .excel_style import (
    AMOUNT,
    INTEGER,
    PERCENT,
    PRICE,
    USD,
    YEARS,
    Formula,
    Tab,
    money_width,
    width,
)


def positions(book: Workbook, result: Result) -> None:
    trades = result.book.trades
    w = money_width(result)
    tab = Tab(
        book,
        result,
        "Positions",
        "Trade valuations in USD",
        [
            width((t.id for t in trades), 18),
            width(result.names, 22),
            width(result.sets, 18),
            15,
            20,
            w,
            w,
            w,
            w,
        ],
    )
    tab.header(
        5,
        (
            "Trade ID",
            "Counterparty",
            "Netting set",
            "Product",
            "Bank side",
            "USD notional",
            "Clean PV",
            "Solo CVA",
            "Mean EPE",
        ),
    )
    for i, t in enumerate(trades, 6):
        x = result.trades[t.id]
        fmt = USD if i == 6 else AMOUNT
        tab.row(
            i,
            (
                t.id,
                t.counterparty,
                t.netting_set,
                t.product,
                t.side,
                t.usd_notional(result.market.spot),
                x.clean,
                x.standalone_cva,
                x.average,
            ),
            (None,) * 5 + (fmt,) * 4,
        )
    total = 6 + len(trades)
    tab.filter(total - 1)
    tab.total(
        total,
        {"G": result.notional, "H": result.clean, "I": result.gross_cva, "J": result.gross.average},
    )
    tab.note(
        total + 2,
        "Solo CVA and mean EPE treat each trade as unsecured and separate. EUR principals convert at spot.",
    )
    tab.note(
        total + 3,
        "The Portfolio sheet holds the original trade, collateral and credit terms for reimport.",
    )


def adjustments(book: Workbook, result: Result) -> None:
    w = money_width(result)
    tab = Tab(
        book,
        result,
        "Adjustments",
        "Signed valuation adjustments by legal agreement in USD",
        [width(result.sets.keys() | result.names.keys(), 25), width(result.names, 23), *([w] * 9)],
    )
    tab.header(
        5,
        (
            "Netting set",
            "Counterparty",
            *COMPONENTS,
            "Total xVA",
            "Unsecured CVA",
            "Mean EPE",
            "Peak PFE 95%",
        ),
    )
    by_name: dict[str, list[int]] = {name: [] for name in result.names}
    for i, (name, entry) in enumerate(result.sets.items(), 6):
        by_name[entry.counterparty].append(i)
        tab.row(
            i,
            (
                name,
                entry.counterparty,
                *entry.xva.items().values(),
                Formula(f"SUM(D{i}:H{i})", entry.xva.total),
                entry.unsecured_cva,
                entry.profile.average,
                entry.profile.peak,
            ),
            (None, None) + (USD if i == 6 else AMOUNT,) * 9,
        )
    total = 6 + len(result.sets)
    tab.total(
        total,
        {
            **dict(zip("DEFGH", result.xva.items().values(), strict=True)),
            "I": result.xva.total,
            "J": result.unsecured_cva,
            "K": result.profile.average,
        },
    )
    tab.note(
        total + 1,
        "Peaks occur at different dates. The portfolio PFE uses the joint path distribution across agreements.",
    )

    # Legal netting is applied before collateral. Positive differences reduce CVA cost.
    start = total + 4
    pos = 6 + len(result.book.trades)
    tab.section(start - 1, "CVA reconciliation", end=2)
    for i, (label, formula, amount, description) in enumerate(
        (
            ("Solo CVA", f"Positions!I{pos}", result.gross_cva, "Trades in isolation"),
            (
                "Netting effect",
                f"J{total}-C{start}",
                result.netting_benefit,
                "Offset within enforceable sets",
            ),
            (
                "Unsecured CVA",
                f"SUM(C{start}:C{start + 1})",
                result.unsecured_cva,
                "Netting without margin",
            ),
            (
                "Margin effect",
                f"D{total}-C{start + 2}",
                result.collateral_benefit,
                "VM, IM and close-out timing",
            ),
            (
                "Portfolio CVA",
                f"SUM(C{start + 2}:C{start + 3})",
                result.xva.cva,
                "Positive effects reduce the cost",
            ),
        ),
        start,
    ):
        tab.row(
            i,
            (label, Formula(formula, amount)),
            (None, USD),
            total=i in (start + 2, start + 4),
            indent=i in (start + 1, start + 3),
        )
        tab.note(i, description, 4)

    tab.section(start + 6, "Valuation in USD", end=2)
    clean = start + 7
    tab.row(clean, ("Clean PV", Formula(f"Positions!H{pos}", result.clean)), (None, USD))
    tab.row(
        clean + 1, ("Total xVA", Formula(f"I{total}", result.xva.total)), (None, USD), indent=True
    )
    tab.row(
        clean + 2,
        ("Adjusted PV", Formula(f"SUM(C{clean}:C{clean + 1})", result.adjusted)),
        (None, USD),
        total=True,
    )
    tab.note(clean, "The bank receives positive cash flows. A negative xVA reduces its value.", 4)
    tab.note(clean + 1, "CVA and DVA reflect default. FVA, MVA and KVA are internal charges.", 4)

    tab.section(start + 11, "Counterparty exposure", end=7)
    tab.sheet.set_row(start + 11, 6)
    tab.header(
        start + 13,
        ("Counterparty", "Sets", "CVA", "Mean EPE", "Peak PFE 95%", "Peak at (yr)", "Peak PFE 99%"),
    )
    for i, (name, profile) in enumerate(result.names.items(), start + 14):
        rows = by_name[name]
        cells = [f"D{n}" for n in rows]
        expression = f"SUM({','.join(cells)})" if len(rows) > 1 else cells[0]
        cva = fsum(x.xva.cva for x in result.sets.values() if x.counterparty == name)
        tab.row(
            i,
            (
                name,
                len(rows),
                Formula(expression, cva),
                profile.average,
                profile.peak,
                profile.peak_time,
                float(profile.pfe99.max()),
            ),
            (None, INTEGER, AMOUNT, AMOUNT, AMOUNT, YEARS, AMOUNT),
        )


def exposure(book: Workbook, result: Result) -> None:
    profile = result.profile
    tab = Tab(
        book,
        result,
        "Exposure",
        "Exposure at each reporting date in USD",
        [19, *([money_width(result)] * 5), 22, 23, 20],
    )
    tab.header(
        5,
        (
            "Time (yr)",
            "EPE",
            "Signed ENE",
            "PFE 95%",
            "PFE 99%",
            "EPE SE",
            "Unsecured EPE",
            "Unsecured PFE 95%",
            "Gross EPE",
        ),
    )
    data = zip(
        profile.times,
        profile.epe,
        profile.ene,
        profile.pfe95,
        profile.pfe99,
        profile.ee_se,
        result.unsecured.epe,
        result.unsecured.pfe95,
        result.gross.epe,
        strict=True,
    )
    for i, values in enumerate(data, 6):
        tab.row(i, values, (PRICE,) + (USD if i == 6 else AMOUNT,) * 8)
    end = 5 + len(profile.times)
    tab.section(end + 2, "Profile statistics", end=5)
    tab.sheet.set_row(end + 2, 6)
    tab.header(end + 4, ("Mean EPE", "Peak PFE 95%", "Peak at (yr)", "Peak PFE 99%"))
    tab.row(
        end + 5,
        (
            profile.average,
            Formula(f"MAX(E6:E{end})", profile.peak),
            Formula(f"INDEX(B6:B{end},MATCH(C{end + 5},E6:E{end},0))", profile.peak_time),
            Formula(f"MAX(F6:F{end})", float(profile.pfe99.max())),
        ),
        (USD, USD, PRICE, USD),
        total=True,
    )
    tab.note(
        end + 7,
        "Mean EPE integrates one exposure per interval over time. EPE SE measures sampling error at each date.",
    )
    tab.note(
        end + 8,
        "Unsecured retains legal netting. Gross sums positive trade exposures before netting or margin.",
    )


def capital(book: Workbook, result: Result) -> None:
    w = money_width(result)
    tab = Tab(
        book,
        result,
        "SA-CCR",
        "SA-CCR exposure at default in USD",
        [
            width(result.sets.keys() | result.trades.keys(), 21),
            width(result.sets, w),
            w,
            w,
            19,
            w,
            w,
            17,
            w,
            w,
            w,
            w,
        ],
    )
    tab.header(
        5,
        (
            "Netting set",
            "Clean MTM",
            "VM",
            "NICA",
            "MPOR (days)",
            "RC",
            "Add-on",
            "Multiplier",
            "PFE",
            "Uncapped EAD",
            "Unmarg. EAD",
            "EAD",
        ),
    )
    agreements = [item.capital for item in result.sets.values()]
    total = 6 + len(agreements)
    alpha = total + 2
    tab.row(alpha, ("Supervisory alpha", agreements[0].alpha), (None, "0.0"))
    tab.note(
        alpha,
        "The cap applies to each agreement separately. A positive VM balance represents cash received by the bank.",
        4,
    )
    tab.note(
        alpha + 1,
        "RC is replacement cost. Regulatory PFE uses supervisory factors and a multiplier. It is separate from simulated quantiles.",
    )
    tab.note(
        alpha + 2,
        "NICA is the counterparty's segregated IM. Regulatory MPOR includes the applicable minimum, in business days.",
    )

    tab.section(alpha + 4, "Hedging sets", end=9)
    tab.sheet.set_row(alpha + 4, 6)
    tab.header(
        alpha + 6,
        (
            "Netting set",
            "Risk class",
            "Hedge",
            "IR < 1Y",
            "IR 1Y to 5Y",
            "IR > 5Y",
            "Effective USD",
            "Factor",
            "Add-on",
        ),
    )
    hedge = alpha + 7
    for i, (name, entry) in enumerate(result.sets.items(), 6):
        c = entry.capital
        start = hedge
        for group in c.hedging_sets:
            tab.row(
                hedge,
                (
                    name,
                    group.asset_class,
                    group.hedging_set,
                    *(group.buckets or (None, None, None)),
                    group.effective_notional,
                    group.supervisory_factor,
                    Formula(f"ABS(H{hedge})*I{hedge}", group.addon),
                ),
                (None, None, None, AMOUNT, AMOUNT, AMOUNT, AMOUNT, PERCENT, AMOUNT),
            )
            hedge += 1
        fmt = USD if i == 6 else AMOUNT
        tab.row(
            i,
            (
                name,
                c.mtm,
                c.vm,
                c.nica,
                c.mpor_days,
                c.rc,
                Formula(f"SUM(J{start}:J{hedge - 1})", c.addon),
                c.multiplier,
                Formula(f"H{i}*I{i}", c.pfe),
                Formula(f"$C${alpha}*(G{i}+J{i})", c.uncapped_ead),
                c.unmargined_ead if c.margined else Formula(f"K{i}", c.uncapped_ead),
                Formula(f"MIN(K{i},L{i})", c.ead),
            ),
            (None, fmt, fmt, fmt, INTEGER, fmt, fmt, PRICE, fmt, fmt, fmt, fmt),
        )
    tab.total(
        total,
        {
            "C": result.clean,
            "D": fsum(c.vm for c in agreements),
            "E": fsum(c.nica for c in agreements),
            "G": fsum(c.rc for c in agreements),
            "H": fsum(c.addon for c in agreements),
            "J": fsum(c.pfe for c in agreements),
            "K": fsum(c.uncapped_ead for c in agreements),
            "L": fsum(c.unmargined_ead for c in agreements),
            "M": result.ead,
        },
    )
    tab.note(
        hedge + 1,
        "Rate buckets show signed effective notionals before supervisory correlation. FX uses the net amount for each currency pair.",
    )
    tab.section(hedge + 3, "Trade inputs to the supervisory calculation")
    tab.sheet.set_row(hedge + 3, 6)
    tab.header(
        hedge + 5,
        (
            "Trade ID",
            "Netting set",
            "Risk class",
            "Hedge",
            "IR bucket",
            "Delta",
            "Duration",
            "Maturity factor",
            "USD notional",
            "Adjusted",
            "Effective",
            "Factor",
        ),
    )
    row = hedge + 6
    for name, entry in result.sets.items():
        for leg in entry.capital.legs:
            adjusted = f"J{row}*H{row}" if leg.duration is not None else f"J{row}"
            tab.row(
                row,
                (
                    leg.trade_id,
                    name,
                    leg.asset_class,
                    leg.hedging_set,
                    leg.bucket,
                    leg.delta,
                    leg.duration,
                    leg.maturity_factor,
                    leg.notional_usd,
                    Formula(adjusted, leg.adjusted_notional),
                    Formula(f"G{row}*K{row}*I{row}", leg.effective_notional),
                    leg.supervisory_factor,
                ),
                (
                    None,
                    None,
                    None,
                    None,
                    INTEGER,
                    "+0;-0;0" if leg.delta.is_integer() else "+0.0000;-0.0000;0",
                    PRICE,
                    PRICE,
                    AMOUNT,
                    AMOUNT,
                    AMOUNT,
                    PERCENT,
                ),
            )
            row += 1
    tab.note(
        row + 1,
        "IR buckets 1, 2 and 3 match the maturity columns above. FX has none. A swaption delta uses Black's formula at a 50% volatility.",
    )
