"""Synthetic-only source fixtures for market ingestion and data-quality controls."""

from __future__ import annotations

import csv
import io
from datetime import datetime, time
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest
import xlsxwriter

from xva_core.curves import (
    custom_template,
    load_custom,
    load_snapshot,
    read_table,
    synthetic_market,
    tenor_years,
)

_HEADER = (
    "family",
    "tenor",
    "swap",
    "value",
    "unit",
    "source",
    "review",
    "update_date",
    "end_date",
    "ticker",
    "field",
    "check",
    "raw_used",
    "raw_unit",
    "capture_date",
    "capture_time",
    "time_zone",
)


def _xlsx(rows: list[dict[str, Any]], *, name: str = "Export", header: int = 5) -> bytes:
    """Generate an in-memory workbook to exercise the exact file boundary."""
    output = io.BytesIO()
    with xlsxwriter.Workbook(output, {"in_memory": True, "strings_to_formulas": False}) as book:
        tab = book.add_worksheet(name)
        date_fmt = book.add_format({"num_format": "yyyy-mm-dd"})
        clock_fmt = book.add_format({"num_format": "hh:mm:ss"})
        tab.write_row(header - 1, 0, list(rows[0]))
        for i, record in enumerate(rows, start=header):
            for j, field in enumerate(rows[0]):
                v = record[field]
                if isinstance(v, datetime):
                    tab.write_datetime(i, j, v, date_fmt)
                elif isinstance(v, time):
                    tab.write_datetime(i, j, v, clock_fmt)
                else:
                    tab.write(i, j, v)
    return output.getvalue()


def _snapshot() -> list[dict[str, Any]]:
    """Small, artificial source data. The only French literals are schema labels."""
    day = datetime(2024, 4, 12)
    end = datetime(2025, 4, 14)
    rows: list[dict[str, Any]] = []
    inputs = [
        ("OIS USD", "1Y", "—", 0.035, "rate", 3.5, "% coté"),
        ("OIS EUR", "1Y", "—", 0.02, "rate", 2, "% coté"),
        ("Spot FX", "Spot", "—", 1.2, "USD/EUR", 1.2, "USD/EUR"),
        ("Forward FX", "1Y", "—", 1.218, "USD/EUR", 180, "points"),
        ("Vol FX", "1Y", "—", 0.09, "vol", 9.0, "% coté"),
        ("CDS CP", "1Y", "—", 0.012, "spread", 120, "pb"),
        ("CDS banque", "1Y", "—", 0.007, "spread", 70, "pb"),
        ("Vol taux USD", "1Y", "2Y", None, "rate/√yr", None, "pb/√an"),
        ("Vol taux EUR", "1Y", "2Y", 0.008, "rate/√yr", 80, "pb/√an"),
    ]
    for family, tenor, swap, value, unit, raw, original in inputs:
        surface = swap != "—"
        quote_date = None if surface else day
        maturity = None if surface or tenor == "Spot" else end
        manual = surface and value is not None
        src = ("SAISI" if manual else "ABSENT") if surface else "AUTO"
        cells = (
            family,
            tenor,
            swap,
            value,
            unit,
            src,
            "À vérifier",
            quote_date,
            maturity,
            None,
            None,
            "Check conventions",
            raw,
            original,
            day if manual else None,
            time(13, 30) if manual else None,
            None,
        )
        rows.append(dict(zip(_HEADER, cells, strict=True)))
    return rows


def _csv(rows: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def _custom() -> list[dict[str, Any]]:
    return read_table(custom_template())


def test_file_formats_match_and_demo_data_is_isolated() -> None:
    public = synthetic_market()
    csv_data = custom_template()
    records = _custom()
    custom = load_custom(csv_data)
    excel = load_custom(_xlsx(records, name="Market", header=1))
    assert custom == excel
    assert custom.source == "Custom Market Data" and custom.private and not public.private
    assert custom.usd == public.usd and custom.eur == public.eur
    assert custom.cpty == public.cpty and custom.bank == public.bank
    assert custom.spot == public.spot and custom.fx_vol == public.fx_vol
    assert custom.usd_hw.points == public.usd_hw.points
    assert custom.usd_hw.calibrated and custom.eur_hw.calibrated
    assert custom.usd_hw.status == "Market calibration"
    assert custom.eur_hw.basis == "€STR"
    assert custom.usd_hw.basis == "SOFR"
    assert custom.available == len(public.quotes)
    assert sum(row.pending for row in custom.quality) == custom.available

    # Perturb one rate in the CSV. This must change the fitted curve,
    # leaving the public market, template and unshocked currency untouched.
    pillar = next(q for q in records if q["family"] == "OIS_USD" and q["tenor"] == "5Y")
    pillar["value"] = float(pillar["value"]) + 0.0001
    bumped = load_custom(_csv(records))
    assert bumped.usd.df(5.0) < public.usd.df(5.0)
    assert bumped.eur == public.eur
    assert bumped.usd_hw.sigma != public.usd_hw.sigma
    assert custom_template() == csv_data


def test_private_schema_preserves_normalized_values_and_quarantines_ibor() -> None:
    market = load_snapshot(_xlsx(_snapshot()))
    assert market.source == "Local Market Snapshot" and market.private
    assert market.as_of == "2024-04-12"
    assert market.available == 8 and len(market.quotes) == 9
    assert market.usd.rates == (0.035,) and market.eur.rates == (0.02,)
    assert market.fx_vol == 0.09 and market.fx_forwards[0].observed == 1.218
    assert market.cpty.spreads == (0.012,) and market.bank.spreads == (0.007,)
    assert market.usd_hw.points[0].observed is None
    assert market.eur_hw.points[0].observed == 0.008
    assert market.eur_hw.points[0].fitted is None
    assert not market.usd_hw.calibrated and not market.eur_hw.calibrated
    assert market.eur_hw.basis == "EUR IBOR"
    assert any("time zone" in warning for warning in market.warnings)
    assert sum(q.pending for q in market.quality) == 8
    assert "1.218" not in repr(market)
    assert "0.035" not in repr(market.quotes[0])
    assert market.quotes[0].end_date == "2025-04-14"
    assert market.quotes[-1].capture_time == "13:30:00"


@pytest.mark.parametrize(
    ("row", "field", "value", "message"),
    [
        (0, "family", "Unknown", "family"),
        (0, "raw_unit", "vol", "raw unit"),
        (0, "unit", "percent", "unit"),
        (0, "update_date", None, "update or capture"),
        (0, "update_date", "2024-01-01", "Inconsistent valuation"),
        (0, "end_date", "2027-01-01", "End date"),
        (0, "source", None, "source"),
        (0, "source", "ABSENT", "missing"),
        (0, "review", "approved without checks", "status"),
        (0, "value", None, "raw quote"),
        (0, "value", False, "numeric"),
        (2, "end_date", "2029-01-01", "spot date"),
        (2, "value", None, "raw quote"),
        (3, "raw_used", 181, "reconciliation"),
        (4, "value", 9, "reconciliation"),
        (5, "raw_used", 12000, "reconciliation"),
        (8, "capture_time", "43:60", "Capture time"),
        (8, "time_zone", "Unknown/Zone", "time zone"),
        (8, "update_date", "2024-04-13", "follows"),
        (8, "raw_used", 8000, "reconciliation"),
    ],
)
def test_snapshot_rejects_bad_metadata_and_scales(
    row: int, field: str, value: Any, message: str
) -> None:
    rows = _snapshot()
    rows[row][field] = value
    with pytest.raises(ValueError, match=message):
        load_snapshot(_xlsx(rows))


def test_snapshot_flags_reconciliation_and_cross_date_limitations() -> None:
    rows = _snapshot()
    rows[0].update(raw_used=None, update_date="2024-04-11", review="Reviewed")
    rows[8].update(capture_time="12:45", time_zone="UTC")
    market = load_snapshot(_xlsx(rows))
    assert any("mixed dates" in warning for warning in market.warnings)
    assert any("raw quote" in warning for warning in market.warnings)
    assert not any("time zone" in warning for warning in market.warnings)
    assert market.as_of == "2024-04-12"
    rows[8].update(capture_date=None, update_date="2024-04-12")
    with pytest.raises(ValueError, match="capture date"):
        load_snapshot(_xlsx(rows))
    with pytest.raises(ValueError, match="spot is required"):
        load_snapshot(_xlsx([row for row in rows[:8] if row["family"] != "Spot FX"]))


def test_snapshot_requires_full_header_and_export_tab() -> None:
    rows = _snapshot()
    with pytest.raises(ValueError, match="Missing worksheet"):
        load_snapshot(_xlsx(rows, name="Market"))
    with pytest.raises(ValueError, match="17-column"):
        load_snapshot(_xlsx([{"value": "a"}]))
    with pytest.raises(ValueError, match="xlsx"):
        load_snapshot(custom_template())


@pytest.mark.parametrize(
    ("family", "field", "value", "message"),
    [
        ("OIS_USD", "family", "XXX", "Unknown"),
        ("OIS_USD", "unit", "percent", "requires the unit"),
        ("OIS_USD", "value", "NaN", "numeric"),
        ("OIS_USD", "value", "1e9999", "finite"),
        ("OIS_USD", "value", "3,8", "decimal point"),
        ("OIS_USD", "value", "3.8", "decimals"),
        ("OIS_USD", "source", None, "source"),
        ("OIS_USD", "source", "=formula()", "unsupported"),
        ("OIS_USD", "as_of", None, "as_of"),
        ("OIS_USD", "as_of", "2024-02-31", "YYYY-MM-DD"),
        ("OIS_USD", "as_of", "2024-02-28", "same valuation date"),
        ("OIS_USD", "swap", "3Y", "Only a swaption"),
        ("OIS_USD", "tenor", "0Y", "positive"),
        ("OIS_USD", "tenor", "80Y", "50 years"),
        ("FX_SPOT", "value", None, "FX_SPOT"),
        ("FX_SPOT", "value", -1, "outrights"),
        ("FX_SPOT", "tenor", "1D", "tenor SPOT"),
        ("FX_FORWARD", "value", 2.3, "parity"),
        ("FX_VOL", "value", 20, "volatility"),
        ("CDS_CP", "value", 0.4, "40% recovery check"),
        ("CDS_BANK", "value", -0.003, "CDS spreads"),
        ("SWAPTION_ESTR", "value", 2, "Normal volatilities"),
        ("SWAPTION_SOFR", "family", "SWAPTION_USD", "Mixed swaption"),
    ],
)
def test_custom_input_controls(family: str, field: str, value: Any, message: str) -> None:
    rows = _custom()
    next(r for r in rows if r["family"] == family)[field] = value
    with pytest.raises(ValueError, match=message):
        load_custom(_csv(rows))


def test_custom_schema_and_duplicate_tenor_aliases() -> None:
    with pytest.raises(ValueError, match="custom market template"):
        load_custom(b"family,tenor\nOIS_USD,1Y\n")
    rows = _custom()
    extra = next(q for q in rows if q["family"] == "CDS_BANK" and q["tenor"] == "1Y")
    with pytest.raises(ValueError, match="Duplicate"):
        load_custom(_csv([*rows, dict(extra, tenor="12M")]))
    for q in rows:
        q["value"] = None
    with pytest.raises(ValueError, match="No dated"):
        load_custom(_csv(rows))


def test_missing_optional_data_is_explicit_and_never_treated_as_zero() -> None:
    required = {"FX_SPOT", "OIS_USD", "OIS_EUR", "CDS_CP", "CDS_BANK"}
    rows = [r for r in _custom() if r["family"] in required]
    for row in rows:
        row.pop("review")
        row.pop("end_date")
    market = load_custom(_csv(rows))
    assert not market.fx_vols and not market.fx_forwards
    assert market.fx_vol == 0.10
    assert any("10% model assumption" in note for note in market.warnings)
    assert not market.usd_hw.calibrated and not market.eur_hw.calibrated
    rows = [r for r in _custom() if not (r["family"] == "FX_VOL" and r["tenor"] == "1Y")]
    market = load_custom(_csv(rows))
    assert any("nearest available" in note for note in market.warnings)
    assert np.isclose(tenor_years("1W"), tenor_years("7D"))


def test_read_table_shape_types_and_file_boundary() -> None:
    rows = read_table(b" A ,B\n0,\n\nname,1\n")
    assert rows == [{"A": "0", "B": None}, {"A": "name", "B": "1"}]
    assert read_table(_xlsx([{"a": 0.25, "b": False}], header=1)) == [{"a": 0.25, "b": False}]
    with pytest.raises(ValueError, match="header"):
        read_table(b"A\n1", header_row=0)
    with pytest.raises(ValueError, match="Duplicate"):
        read_table(b"A,a\n1,2")
    with pytest.raises(ValueError, match="non-empty text header"):
        read_table(b"a,,b\n1,2,3")
    with pytest.raises(ValueError, match="outside"):
        read_table(b"A,B\n1,2,3")
    with pytest.raises(ValueError, match="null"):
        read_table(b"A\n\x00")
    with pytest.raises(ValueError, match="48 columns"):
        read_table(b"A," * 48 + b"Y\n1")
    with pytest.raises(ValueError, match="2,048 data rows"):
        read_table(b"A\n" + b"1\n" * 2049)
    with pytest.raises(ValueError, match="no observations"):
        read_table(b"A\n")
    with pytest.raises(ValueError, match="4 MiB"):
        read_table(b"")
    with pytest.raises(ValueError, match="4 MiB"):
        read_table(bytes(4 * 1024**2 + 1))
    with pytest.raises(ValueError, match="Cannot read"):
        read_table(b"PKunknown")
    with pytest.raises(ValueError, match="Cannot read"):
        read_table(b"\xff")
    for names in (["xl/vbaProject.bin"], [str(i) for i in range(513)]):
        output = io.BytesIO()
        with ZipFile(output, "w") as archive:
            for name in names:
                archive.writestr(name, b"")
        with pytest.raises(ValueError, match="macros|limit"):
            read_table(output.getvalue())


def test_economic_outliers_and_missing_dates_have_visible_quality_notices() -> None:
    records = _custom()
    for q in records:
        if q["family"] == "FX_VOL" and q["tenor"] == "1M":
            q["value"] = 0.60
        if q["family"] == "SWAPTION_SOFR":
            q["value"] = 0.10
    market = load_custom(_csv(records))
    assert market.usd_hw.at_bound
    assert any("total variance" in warning for warning in market.warnings)
    assert any("bound" in warning for warning in market.warnings)
    assert any("RMSE" in warning for warning in market.warnings)
    rows = _snapshot()
    rows[0]["end_date"] = None
    local = load_snapshot(_xlsx(rows))
    assert any("lack source end dates" in warning for warning in local.warnings)


def test_excel_shape_caps_are_enforced_before_import() -> None:
    with pytest.raises(ValueError, match="48 columns"):
        read_table(_xlsx([{f"c{i}": i for i in range(49)}], header=1))
    with pytest.raises(ValueError, match="2,048 data rows"):
        read_table(_xlsx([{"value": i} for i in range(2049)], header=1))


def test_snapshot_rate_and_cds_cells_drive_different_economic_outputs() -> None:
    """Hold the transaction fixed while changing observations in the input bytes."""
    from xva_core.domain import Agreement, Book, Credit, Settings, Trade
    from xva_core.engine.valuation import value

    trade = Trade("F", "FX", "Client", "N", "EUR", 1e6, 1, 1.10, 1)
    book = Book("Spot hedge", (trade,), (Agreement("N", "Client"),), (("Client", Credit()),))
    settings = Settings(paths=64, steps_per_year=4)
    rows = _snapshot()
    base = value(book, load_snapshot(_xlsx(rows)), settings)
    assert base.clean == pytest.approx(1e6 * (1.2 / 1.02 - 1.10 / 1.035), abs=1e-7)
    rows[0].update(value=0.04, raw_used=4)
    rates = value(book, load_snapshot(_xlsx(rows)), settings)
    assert rates.clean - base.clean == pytest.approx(1.10e6 * (1 / 1.035 - 1 / 1.04))
    assert rates.xva.cva < base.xva.cva < 0

    rows = _snapshot()
    rows[5].update(value=0.015, raw_used=150)
    wider = value(book, load_snapshot(_xlsx(rows)), settings)
    assert wider.clean == base.clean
    assert wider.xva.cva < base.xva.cva
    np.testing.assert_array_equal(wider.profile.pfe95, base.profile.pfe95)
    assert base.run_id == rates.run_id == wider.run_id


def test_recalibrated_swaption_vols_reach_simulation_without_restriking() -> None:
    from xva_core.domain import Agreement, Book, Credit, Settings, Trade
    from xva_core.engine.valuation import value

    market = load_custom(custom_template())
    swap = Trade("S", "IRS", "Client", "N", "USD", 20e6, 5, market.usd.par(5), 1, 1.0)
    book = Book("Rates", (swap,), (Agreement("N", "Client"),), (("Client", Credit()),))
    settings = Settings(paths=256, steps_per_year=4)
    base = value(book, market, settings)
    records = _custom()
    for q in records:
        if q["family"] == "SWAPTION_SOFR":
            q["value"] = float(q["value"]) * 1.25
    shocked = value(book, load_custom(_csv(records)), settings)
    assert shocked.market.usd_hw.sigma > market.usd_hw.sigma
    assert shocked.clean == base.clean == pytest.approx(0, abs=1e-7)
    assert shocked.profile.peak > base.profile.peak
    assert shocked.xva.cva < base.xva.cva
    assert shocked.run_id == base.run_id


def test_mixed_date_expired_quote_cannot_build_a_live_curve() -> None:
    rows = _snapshot()
    rows[0].update(tenor="1D", update_date="2024-04-08", end_date="2024-04-09")
    with pytest.raises(ValueError, match="expired"):
        load_snapshot(_xlsx(rows))


def test_equidistant_fx_vols_use_shorter_tenor() -> None:
    rows = [r for r in _custom() if r["family"] != "FX_VOL"]
    for tenor, v in [("13M", "0.14"), ("11M", "0.09")]:
        rows.append(dict(rows[0], family="FX_VOL", tenor=tenor, unit="vol", value=v, end_date=""))
    assert load_custom(_csv(rows)).fx_vol == pytest.approx(0.09)
