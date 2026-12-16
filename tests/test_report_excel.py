"""Read the actual Excel bytes, checking formulas, stored values and portable inputs."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import replace
from datetime import datetime
from io import BytesIO
from math import isfinite
from zipfile import ZipFile

import numpy as np
import pytest
from openpyxl import load_workbook
from openpyxl.workbook.workbook import Workbook

from xva_core.curves import CUSTOM, SNAPSHOT, Market
from xva_core.curves.market import build_market
from xva_core.deal import Deal, incremental
from xva_core.domain import CSA, Agreement, Book, Credit, Settings, Trade
from xva_core.engine.credit import credit_curves, model_for
from xva_core.engine.results import Result
from xva_core.engine.valuation import value
from xva_core.portfolios import candidate, preset
from xva_core.pricing import fx_forward_vol
from xva_core.reporting.excel import excel_report
from xva_core.risk import Shock, impact, sensitivities, stress_suite
from xva_core.storage import HEADERS, import_book


@pytest.fixture(scope="module")
def blob(base_run: Result) -> bytes:
    return excel_report(base_run)


@pytest.fixture(scope="module")
def ticket(base_run: Result) -> Deal:
    b, m, s = base_run.book, base_run.market, base_run.settings
    return incremental(b, candidate(b, m, s), m, s)


def read(data: bytes, *, formulas: bool = False) -> Workbook:
    return load_workbook(BytesIO(data), data_only=not formulas)


REFERENCE = re.compile(r"(?:'?([A-Z][\w -]*?)'?!)?\b([A-Z]{1,2}\d+)(?::([A-Z]{1,2}\d+))?\b")


def numbers(values: Iterable[object]) -> Iterator[float]:
    for x in values:
        if isinstance(x, list):
            yield from numbers(x)
        elif isinstance(x, (int, float)):
            yield x


FUNCTIONS = {
    "SUM": lambda *values: sum(numbers(values)),
    "MAX": lambda *values: max(numbers(values)),
    "MIN": lambda *values: min(numbers(values)),
    "ABS": abs,
    "INDEX": lambda column, position: column[position - 1],
    "MATCH": lambda target, column, _: column.index(target) + 1,
}


def recalculate(data: bytes, changes: dict[str, float] | None = None) -> dict[str, float]:
    """Compute every formula from the typed cells, without its stored result."""
    doc = read(data, formulas=True)
    known: dict[str, object] = dict(changes or {})

    def content(sheet: str, ref: str) -> object:
        key = f"{sheet}!{ref}"
        if key not in known:
            typed = doc[sheet][ref]
            known[key] = compute(sheet, typed.value) if typed.data_type == "f" else typed.value
        return known[key]

    def compute(sheet: str, formula: str) -> float:
        def insert(match: re.Match[str]) -> str:
            name, first, last = match[1] or sheet, match[2], match[3]
            if not last:
                return f"({content(name, first)!r})"
            block = doc[name][f"{first}:{last}"]
            return repr([content(name, cell.coordinate) for row in block for cell in row])

        expression = REFERENCE.sub(insert, formula[1:].replace("$", ""))
        return float(eval(expression, {"__builtins__": {}}, FUNCTIONS))

    return {
        f"{sheet.title}!{cell.coordinate}": compute(sheet.title, cell.value)
        for sheet in doc
        for row in sheet
        for cell in row
        if cell.data_type == "f"
    }


def test_summary_and_agreement_totals_reconcile(blob: bytes, base_run: Result) -> None:
    r = base_run
    doc = read(blob)
    assert {"Ticket", "Stress", "Sensitivities"}.isdisjoint(doc.sheetnames)
    top = doc["Summary"]
    assert top["C3"].value == datetime.fromisoformat(r.market.as_of)
    assert top["D3"].value == r.market.source
    assert top["B30"].value == r.settings.paths
    assert top["D30"].value == r.settings.seed
    assert top["I30"].value == r.run_id
    expected = {
        "E6": r.notional,
        "F6": r.clean,
        "G6": r.xva.total,
        "H6": r.adjusted,
        "I6": r.ead,
        "G9": r.uncertainty.se,
        "H9": r.uncertainty.lower,
        "I9": r.uncertainty.upper,
        "I13": r.profile.average,
        "I14": r.profile.peak,
        "I15": r.profile.peak_time,
        "I16": float(r.profile.pfe99.max()),
        "I19": r.gross_cva,
        "I20": r.netting_benefit,
        "I21": r.collateral_benefit,
        "I22": r.xva.cva,
        "I24": r.cva_uncertainty.lower,
        "I25": r.cva_uncertainty.upper,
    }
    for ref, amount in expected.items():
        assert top[ref].value == pytest.approx(amount, rel=1e-12), ref
    lines = doc["Adjustments"]
    for i, (name, entry) in enumerate(r.sets.items(), 6):
        assert lines[f"B{i}"].value == name
        assert lines[f"C{i}"].value == entry.counterparty
        nums = [lines[f"{col}{i}"].value for col in "DEFGH"]
        assert nums == pytest.approx(list(entry.xva.items().values()))
        assert lines[f"I{i}"].value == pytest.approx(sum(map(float, nums)))
    for i, (name, risk) in enumerate(r.trades.items(), 6):
        assert doc["Positions"][f"B{i}"].value == name
        assert doc["Positions"][f"H{i}"].value == pytest.approx(risk.clean)
        assert doc["Positions"][f"I{i}"].value == pytest.approx(risk.standalone_cva)


def test_every_exposure_date_and_native_numeric_chart(blob: bytes, base_run: Result) -> None:
    p = base_run.profile
    last = len(p.times) + 5
    cells = read(blob)["Exposure"]
    values = list(cells.iter_rows(min_row=6, max_row=last, min_col=2, max_col=10, values_only=True))
    expected = np.stack(
        (
            p.times,
            p.epe,
            p.ene,
            p.pfe95,
            p.pfe99,
            p.ee_se,
            base_run.unsecured.epe,
            base_run.unsecured.pfe95,
            base_run.gross.epe,
        ),
        axis=1,
    )
    np.testing.assert_allclose(np.asarray(values, dtype=float), expected, rtol=1e-13)
    with ZipFile(BytesIO(blob)) as archive:
        xml = archive.read("xl/charts/chart1.xml").decode()
        assert "<c:scatterChart>" in xml
        assert xml.count("<c:ser>") == 4
        assert xml.count("Exposure!$B$6:$B$" + str(last)) == 4
        for letter in "CDEF":
            assert "Exposure!$" + letter + "$6:$" + letter + "$" + str(last) in xml
        assert not any("vbaProject" in p or "externalLinks" in p for p in archive.namelist())


def test_zero_offset_and_separate_agreements_for_the_same_name(
    demo_market: Market, fast: Settings
) -> None:
    book = preset("Offset & netting", demo_market)
    netted = value(book, demo_market, fast)
    assert read(excel_report(netted))["Summary"]["I14"].value == 0
    first, second = book.trades
    split = replace(book, trades=(first, replace(second, netting_set=book.agreements[1].name)))
    result = value(split, demo_market, fast)
    assert len(result.sets) == 2 and len(result.names) == 1
    data = excel_report(result)
    lines = read(data)["Adjustments"]
    row = lines.max_row
    assert lines[f"C{row}"].value == 2
    assert lines[f"D{row}"].value == pytest.approx(result.xva.cva)
    assert read(data, formulas=True)["Adjustments"][f"D{row}"].value == "=SUM(D6,D7)"


def test_capital_columns_and_binding_cap(base_run: Result) -> None:
    owner = Agreement("Set 1", "New name", CSA(True, threshold=100e6))
    trade = Trade("Swap", "IRS", owner.counterparty, owner.name, "USD", 1e6, 3, 0.02, 1, start=1)
    other = Book("Payer", (trade,), (owner,), ((owner.counterparty, Credit()),))
    capped = value(other, base_run.market, base_run.settings)
    assert capped.sets[owner.name].capital.capped
    for result in (base_run, capped):
        data = excel_report(result)
        numbers = read(data)["SA-CCR"]
        formulas = read(data, formulas=True)["SA-CCR"]
        for i, group in enumerate(result.sets.values(), 6):
            item = group.capital
            values = [numbers[f"{c}{i}"].value for c in "CDEGHIJKLM"]
            assert values == pytest.approx(
                [
                    item.mtm,
                    item.vm,
                    item.nica,
                    item.rc,
                    item.addon,
                    item.multiplier,
                    item.pfe,
                    item.uncapped_ead,
                    item.unmargined_ead,
                    item.ead,
                ]
            )
            assert formulas[f"J{i}"].value == f"=H{i}*I{i}"
            assert formulas[f"M{i}"].value == f"=MIN(K{i},L{i})"
        end = 6 + len(result.sets)
        assert numbers[f"M{end}"].value == pytest.approx(result.ead)
        assert formulas[f"M{end}"].value == f"=SUM(M6:M{end - 1})"
        detail = {row[1].value: row for row in numbers if row[1].value in result.trades}
        assert detail.keys() == result.trades.keys()
        for entry in result.sets.values():
            for leg in entry.capital.legs:
                row = detail[leg.trade_id]
                assert row[10].value == pytest.approx(leg.adjusted_notional)
                assert row[11].value == pytest.approx(leg.effective_notional)


def test_reimport_typed_portfolio_exactly(demo_market: Market, fast: Settings) -> None:
    # IDs with leading zeros, one negative coupon requiring 17 significant digits
    # and all 100 active positions should survive the raw XLSX round trip.
    source = preset("Cross-asset", demo_market)
    trades = tuple(
        replace(source.trades[i % len(source.trades)], id=f"{i:04d}") for i in range(100)
    )
    book = replace(source, trades=(replace(trades[0], strike=-1 / 365), *trades[1:]))
    data = excel_report(value(book, demo_market, fast))
    source_tab = read(data)["Portfolio"]
    assert tuple(c.value for c in source_tab[5]) == HEADERS
    assert source_tab.max_row == 105
    assert source_tab["A6"].value == "0000"
    assert source_tab["H6"].data_type == "n"
    assert not source_tab["L6"].value
    assert source_tab["M6"].data_type == "b"
    restored = import_book(data, "Portfolio", header_row=5)
    assert restored.trades == book.trades
    assert dict(restored.credits) == dict(book.credits)
    for agreement in book.active:
        assert agreement == restored.agreement(agreement.name)


def test_market_diagnostics_with_overrides_and_missing_points(
    demo_market: Market, fast: Settings
) -> None:
    quotes = tuple(
        replace(q, value=None)
        if (q.family, q.tenor) in {("FX_VOL", "1M"), ("FX_FORWARD", "3M")}
        else q
        for q in demo_market.quotes
    )
    market = build_market(quotes, demo_market.as_of, demo_market.source)
    settings = replace(fast, sigma_usd=0.015, fx_vol=0.19)
    r = value(preset("Rates", market), market, settings)
    doc = read(excel_report(r))
    assumptions = doc["Assumptions"]
    assert assumptions["C25"].value == 0.19 and assumptions["C28"].value == 0.015
    assert "override" in str(assumptions["E28"].value)
    assert assumptions["E43"].value == r.valuation_id
    rates = doc["Market"]
    spot = 7 + len(market.usd.times)
    assert rates[f"C{spot}"].value == market.spot
    assert rates["I6"].value == pytest.approx(market.fx_forward(market.usd.times[0]))
    assert rates[f"G{spot + 5}"].value == pytest.approx(
        fx_forward_vol(model_for(market, settings), 1 / 12)
    )
    assert rates[f"H{spot + 5}"].value is None and rates[f"E{spot + 6}"].value is None
    cp, bank = credit_curves(market, dict(r.book.credits)[next(iter(r.names))], settings)
    sheet = doc["Credit"]
    for i, curve in ((6, bank), (6 + len(bank.times), cp)):
        assert sheet[f"G{i}"].value == pytest.approx(curve.spreads[0] * 1e4)
        assert sheet[f"H{i}"].value == pytest.approx(curve.fitted[0] * 1e4)
        assert sheet[f"J{i}"].value == pytest.approx(curve.survival(curve.times[0]))
        assert sheet[f"K{i}"].value == pytest.approx(1 - curve.survival(curve.times[0]))


def test_formulas_recalculate_to_the_stored_values(base_run: Result, ticket: Deal) -> None:
    case = impact(base_run, Shock("Clients", "+50 bp", cp_bp=50))
    data = excel_report(base_run, ticket, (case,), (case,))
    stored, computed = read(data), recalculate(data)
    assert len(computed) > 200
    for key, amount in computed.items():
        sheet, ref = key.split("!")
        assert amount == pytest.approx(stored[sheet][ref].value, rel=1e-9, abs=1e-9), key

    # A typed amount must carry through the totals to the front page.
    cva = stored["Adjustments"]["D6"].value
    moved = recalculate(data, {"Adjustments!D6": cva + 1})
    for ref in ("G6", "H6", "B9"):
        key = f"Summary!{ref}"
        assert moved[key] - computed[key] == pytest.approx(1)
    assert moved["Summary!I6"] == computed["Summary!I6"]


def test_full_report_cached_values_and_live_links(base_run: Result, ticket: Deal) -> None:
    stress, risk = stress_suite(base_run), sensitivities(base_run)
    data = excel_report(base_run, ticket, stress, risk)
    formulas, values = read(data, formulas=True), read(data)
    for sheet in formulas:
        assert sheet["B3"].value == sheet.title
        assert sheet.sheet_view.showGridLines is False
        assert sheet.page_setup.orientation == "landscape"
        assert sheet.page_setup.fitToWidth == 1
        for row in sheet:
            for cell in row:
                if cell.data_type == "f":
                    cached = values[sheet.title][cell.coordinate].value
                    assert isinstance(cached, (float, int)) and isfinite(cached)
                    assert "#REF!" not in str(cell.value)
    assert formulas["Summary"]["H6"].value == "=Adjustments!C22"
    assert formulas["Adjustments"]["C22"].value == "=SUM(C20:C21)"
    assert formulas["Adjustments"]["I6"].value == "=SUM(D6:H6)"
    assert formulas["Adjustments"]["I9"].value == "=SUM(I6:I8)"
    assert formulas["Positions"]["H15"].value == "=SUM(H6:H14)"
    ticket_tab = values["Ticket"]
    assert ticket_tab["E23"].value == pytest.approx(ticket.delta.total)
    assert ticket_tab["G23"].value == pytest.approx(ticket.benefit)
    assert ticket_tab["G25"].value == pytest.approx(ticket.netting_benefit)
    assert ticket_tab["E24"].value == pytest.approx(ticket.adjusted)
    assert ticket_tab["E30"].value == pytest.approx(ticket.quote)
    for name, cases in (("Stress", stress), ("Sensitivities", risk)):
        for i, case in enumerate(cases, 6):
            assert values[name][f"B{i}"].value == case.name
            assert values[name][f"C{i}"].value == case.unit
            assert formulas[name][f"J{i}"].value == f"=SUM(E{i}:I{i})"
            assert formulas[name][f"K{i}"].value == f"=SUM(D{i},J{i})"
            expected = [
                case.clean,
                *case.xva.items().values(),
                case.xva.total,
                case.adjusted,
                case.peak,
                case.ead,
            ]
            assert [values[name][f"{c}{i}"].value for c in "DEFGHIJKLM"] == pytest.approx(expected)


def test_quote_on_revised_terms_with_extra_events(base_run: Result) -> None:
    a = replace(base_run.book.agreements[0], csa=CSA(True, 12345, 1000, 3, 7, 31500))
    revised = base_run.book.with_terms(a, Credit(35.5, 0.42))
    fx = Trade("FX-NEW", "FX", a.counterparty, a.name, "EUR", 1.3e6, 1.123, 1.12, -1)
    deal = incremental(revised, fx, base_run.market, base_run.settings)
    assert base_run.run_id != deal.before.run_id
    t = read(excel_report(base_run, deal))["Ticket"]
    assert t["D29"].value == "Shift (pips)" and t["E30"].value == pytest.approx(deal.quote)
    assert t["H9"].value == 35.5 and t["I9"].value == 0.42
    assert t["E12"].value == 31500 and t["F12"].value == deal.before.run_id
    assert "revised" in str(t["B35"].value)


def test_swaption_premium_delta_and_reimport(demo_market: Market, fast: Settings) -> None:
    book = preset("Rate options", demo_market)
    r = value(book, demo_market, fast)
    deal = incremental(book, replace(book.trades[2], id="NEW"), demo_market, fast)
    data = excel_report(r, deal)
    assert import_book(data, "Portfolio", header_row=5).trades == book.trades
    values, formulas = read(data), read(data, formulas=True)
    tab = values["Ticket"]
    assert tab["B29"].value == "Fair premium" and tab["D29"].value == "Shift (bp)"
    assert tab["B30"].value == pytest.approx(deal.fair)
    assert tab["C30"].value == pytest.approx(deal.trade.notional * demo_market.spot * 1e-4)
    assert tab["E30"].value == pytest.approx(deal.quote)
    assert formulas["Ticket"]["E30"].value == "=B30+D30/10000"
    legs = {leg.trade_id: leg for s in r.sets.values() for leg in s.capital.legs}
    found = 0
    for row in values["SA-CCR"].iter_rows(min_col=2, max_col=12, values_only=True):
        if row[0] in legs and row[2] == "IR":
            leg = legs[row[0]]
            assert row[5] == pytest.approx(leg.delta)
            assert row[10] == pytest.approx(leg.effective_notional)
            found += 1
    assert found == len(book.trades)


def test_untrusted_case_names_are_literal_strings(base_run: Result) -> None:
    case = impact(base_run, Shock("=1+2", "https://example.invalid"))
    sheet = read(excel_report(base_run, stresses=(case,)), formulas=True)["Stress"]
    assert sheet["B6"].data_type == "s" and sheet["B6"].value == case.name
    assert sheet["C6"].value == case.unit and sheet["C6"].hyperlink is None


@pytest.mark.parametrize("source", [SNAPSHOT, CUSTOM, "Other"])
def test_private_data_blocked_before_render(
    base_run: Result, ticket: Deal, source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("A private object reached the workbook writer")

    monkeypatch.setattr("xva_core.reporting.excel.Workbook", unexpected)
    private = replace(base_run, market=replace(base_run.market, source=source))
    with pytest.raises(ValueError, match="Synthetic Demo"):
        excel_report(private)
    for deal in (
        replace(ticket, before=private),
        replace(ticket, after=private),
        replace(ticket, standalone=private),
    ):
        with pytest.raises(ValueError, match="Synthetic Demo"):
            excel_report(base_run, deal)
    case = replace(impact(base_run, Shock("Unchanged", "0 bp")), private=True)
    with pytest.raises(ValueError, match="Synthetic Demo"):
        excel_report(base_run, stresses=(case,))
    with pytest.raises(ValueError, match="Synthetic Demo"):
        excel_report(base_run, sensitivities=(case,))


def test_stale_ticket_or_impact_is_rejected(base_run: Result, ticket: Deal) -> None:
    case = impact(base_run, Shock("Funding", "5 bp", funding_bp=5))
    # Same event grid and seed, different funding economics.
    stale = replace(base_run, settings=replace(base_run.settings, funding=0.01))
    assert stale.run_id == base_run.run_id and stale.valuation_id != base_run.valuation_id
    with pytest.raises(ValueError, match="Run risk"):
        excel_report(stale, stresses=(case,))
    with pytest.raises(ValueError, match="Run risk"):
        excel_report(base_run, sensitivities=(replace(case, run_id="old"),))
    for other in (
        replace(ticket, trade=replace(ticket.trade, strike=0.03)),
        replace(ticket, standalone=ticket.after),
        replace(ticket, before=stale),
    ):
        with pytest.raises(ValueError, match="Reprice"):
            excel_report(base_run, other)


def test_nonfinite_engine_result_is_rejected(base_run: Result) -> None:
    with pytest.raises(ValueError, match="numerical range"):
        excel_report(replace(base_run, uncertainty=replace(base_run.uncertainty, se=float("nan"))))
    with pytest.raises(ValueError, match="numerical range"):
        excel_report(replace(base_run, profile=replace(base_run.profile, average=float("inf"))))
