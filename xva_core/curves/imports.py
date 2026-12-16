"""Private snapshot and custom data readers with strict unit and date controls."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import replace
from datetime import date, datetime, time
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .demo import CUSTOM_HEADER
from .market import CUSTOM, SNAPSHOT, Market, Quote, build_market
from .table import read_table

_SNAPSHOT_HEADER = (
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

# Only literal schema labels are mapped. Neither fitted parameters nor raw
# observations are populated from this dictionary.
_FAMILIES = {
    "OIS USD": "OIS_USD",
    "OIS EUR": "OIS_EUR",
    "Spot FX": "FX_SPOT",
    "Forward FX": "FX_FORWARD",
    "Vol FX": "FX_VOL",
    "CDS CP": "CDS_CP",
    "CDS banque": "CDS_BANK",
    "Vol taux USD": "SWAPTION_USD",
    "Vol taux EUR": "SWAPTION_EUR_IBOR",
}
_RAW_UNITS = {
    "rate": ("% coté", 0.01, "percent"),
    "vol": ("% coté", 0.01, "percent"),
    "rate/sqrt(yr)": ("pb/√an", 0.0001, "bp/sqrt(yr)"),
    "spread": ("pb", 0.0001, "bp"),
    "FX_SPOT": ("USD/EUR", 1.0, "USD/EUR"),
    "FX_FORWARD": ("points", 0.0001, "points"),
}


def _text(cell: Any, name: str, *, optional: bool = False) -> str:
    if optional and cell is None:
        return ""
    if not isinstance(cell, str) or not cell or len(cell) > 180 or not cell.isprintable():
        raise ValueError(f"{name} must be a non-empty text field up to 180 characters.")
    if cell[0] in ("=", "+", "-", "@") or "<" in cell or ">" in cell:
        raise ValueError(f"The {name} field contains unsupported markup or a formula.")
    return cell


def _number(cell: Any, name: str) -> float | None:
    if cell is None:
        return None
    if isinstance(cell, bool) or not isinstance(cell, int | float | str):
        raise ValueError(f"{name} must be numeric or empty.")
    if isinstance(cell, str) and not re.fullmatch(
        r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", cell
    ):
        raise ValueError(f"{name} must be numeric. Use a decimal point and no unit suffix.")
    result = float(cell)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _date(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            pass
    raise ValueError(f"{name} must be an Excel date or YYYY-MM-DD.")


def _clock(cell: Any, zone: str) -> str | None:
    if zone:
        try:
            ZoneInfo(zone)
        except (ValueError, ZoneInfoNotFoundError):
            raise ValueError("Provide a valid IANA time zone.") from None
    if cell is None:
        return None
    if isinstance(cell, time):
        return cell.isoformat()
    try:
        return time.fromisoformat(str(cell)).isoformat()
    except ValueError:
        raise ValueError("Capture time must be HH:MM or HH:MM:SS.") from None


def _review(cell: Any) -> str:
    name = _text(cell, "review").casefold()
    if name in {"pending", "à vérifier", "unverified"}:
        return "Pending"
    if name in {"reviewed", "verified", "vérifié", "validé"}:
        return "Reviewed"
    raise ValueError("Review status must be Pending or Reviewed.")


def _snapshot_row(row: dict[str, Any]) -> Quote:
    family = _FAMILIES.get(_text(row["family"], "family"))
    if family is None:
        raise ValueError("Unknown snapshot family. Check the Export schema.")
    source = _text(row["source"], "source")
    source = {"AUTO": "Vendor feed", "SAISI": "Manual entry", "ABSENT": "Missing"}.get(
        source, source
    )
    value = _number(row["value"], "value")
    if source == "Missing" and value is not None:
        raise ValueError("An observation marked missing cannot contain a quote.")
    swap = "" if row["swap"] in (None, "-", "—") else _text(row["swap"], "swap").upper()
    unit = _text(row["unit"], "unit")
    unit = "rate/sqrt(yr)" if unit == "rate/√yr" else unit
    capture = _date(row["capture_date"], "capture_date")
    update = _date(row["update_date"], "update_date")
    if value is not None and not (capture or update):
        raise ValueError("A populated observation requires an update or capture date.")
    zone = _text(row["time_zone"], "time_zone", optional=True)
    clock = _clock(row["capture_time"], zone)
    if clock and not capture:
        raise ValueError("A capture time requires a capture date.")
    if capture and update and capture < update:
        raise ValueError("The quote update follows the capture date.")
    _text(row["check"], "check", optional=True)
    return Quote(
        family,
        _text(row["tenor"], "tenor").upper(),
        swap,
        value,
        unit,
        source,
        _review(row["review"]),
        update,
        _date(row["end_date"], "end_date"),
        _text(row["ticker"], "ticker", optional=True) or None,
        _text(row["field"], "field", optional=True) or None,
        "Missing" if value is None else "Review conventions",
        _number(row["raw_used"], "raw_used"),
        _text(row["raw_unit"], "raw_unit", optional=True) or None,
        capture,
        clock,
        zone or None,
    )


def _reconcile(q: Quote, spot: float | None) -> Quote:
    """Check normalized values against raw values, never convert value twice."""
    key = q.family if q.family in ("FX_SPOT", "FX_FORWARD") else q.unit
    if key not in _RAW_UNITS:
        raise ValueError(f"Unknown normalized unit in {q.family}.")
    expected, scale, unit = _RAW_UNITS[key]
    if q.raw_unit and q.raw_unit != expected:
        raise ValueError(f"Unexpected raw unit for {q.family}.")
    if q.raw_used is not None:
        if q.value is None or not q.raw_unit:
            raise ValueError("A raw quote requires a normalized value and a raw unit.")
        raw = q.raw_used * scale
        if key == "FX_FORWARD":
            if spot is None:
                raise ValueError("Valid spot is required to reconcile FX forward points.")
            raw += spot
        if not math.isclose(q.value, raw, rel_tol=1e-8, abs_tol=1e-9):
            raise ValueError(f"{q.family} at {q.tenor} fails the raw unit reconciliation.")
    return replace(q, raw_unit=unit if q.raw_unit else None)


def _dates(quotes: tuple[Quote, ...], *, snapshot: bool) -> tuple[str, tuple[str, ...]]:
    dated = [q.update_date or q.capture_date for q in quotes if q.value is not None]
    valid = [d for d in dated if d]
    if not valid:
        raise ValueError("No dated observations available.")
    as_of = max(valid)
    warnings = []
    if len(set(valid)) > 1:
        if not snapshot or (date.fromisoformat(as_of) - date.fromisoformat(min(valid))).days > 5:
            raise ValueError("Inconsistent valuation dates. Supply a single market snapshot.")
        warnings.append(
            "Prices use mixed dates within five days. The latest sets the valuation date."
        )

    for q in quotes:
        if not q.end_date:
            continue
        origin = date.fromisoformat(q.update_date or q.capture_date or as_of)
        distance = (date.fromisoformat(q.end_date) - origin).days
        if q.family == "FX_SPOT":
            if not 0 <= distance <= 7:
                raise ValueError("FX spot date falls outside the supported settlement window.")
        elif q.value is not None and q.end_date <= as_of:
            raise ValueError(
                f"End date is inconsistent with valuation. {q.family} {q.tenor} has expired."
            )
        elif distance <= 0 or abs(distance - 365.25 * q.time) > 7:
            raise ValueError(f"End date is inconsistent with the {q.family} {q.tenor} tenor.")

    if snapshot:
        warnings.append(
            "Check source maturities before trading. Schedules use nominal tenors without calendars."
        )
        if any(
            q.value is not None
            and not q.end_date
            and q.family != "FX_SPOT"
            and not q.family.startswith("SWAPTION")
            for q in quotes
        ):
            warnings.append(
                "Some maturities lack source end dates. Only nominal tenors are available."
            )
        if any(q.capture_time and not q.time_zone for q in quotes):
            warnings.append(
                "One or more capture times lack a time zone. Intraday ordering is unconfirmed."
            )
        if any(q.value is not None and q.raw_used is None for q in quotes):
            warnings.append("Some values lack a raw quote for the unit reconciliation.")
    return as_of, tuple(warnings)


def _convert(
    rows: list[dict[str, Any]], parser: Callable[[dict[str, Any]], Quote]
) -> tuple[Quote, ...]:
    quotes = []
    for index, row in enumerate(rows, start=1):
        try:
            quotes.append(parser(row))
        except ValueError as exc:
            raise ValueError(f"Observation {index}. {exc}") from exc
    return tuple(quotes)


def load_snapshot(data: bytes) -> Market:
    """Read the local Export worksheet without retaining the file or any global cache."""
    if not data.startswith(b"PK"):
        raise ValueError("A local snapshot must be an .xlsx workbook with an Export sheet.")
    records = read_table(data, sheet="Export", header_row=5)
    if set(records[0]) != set(_SNAPSHOT_HEADER):
        raise ValueError("The Export header on row 5 must match the 17-column snapshot schema.")
    raw = _convert(records, _snapshot_row)
    spot = next((q.value for q in raw if q.family == "FX_SPOT"), None)
    quotes = tuple(_reconcile(q, spot) for q in raw)
    as_of, warnings = _dates(quotes, snapshot=True)
    return build_market(quotes, as_of, SNAPSHOT, warnings)


def _custom_row(row: dict[str, Any]) -> Quote:
    date_text = _date(row["as_of"], "as_of")
    if not date_text:
        raise ValueError("Every custom observation requires as_of.")
    return Quote(
        _text(row["family"], "family").upper(),
        _text(row["tenor"], "tenor").upper(),
        _text(row["swap"], "swap", optional=True).upper(),
        _number(row["value"], "value"),
        _text(row["unit"], "unit"),
        _text(row["source"], "source"),
        _review(row.get("review") or "Pending"),
        date_text,
        _date(row.get("end_date"), "end_date"),
    )


def load_custom(data: bytes) -> Market:
    """Parse custom quote rows with a single ISO valuation date and explicit units."""
    records = read_table(data)
    headers = set(records[0])
    if not set(CUSTOM_HEADER[:7]) <= headers <= set(CUSTOM_HEADER):
        raise ValueError(
            "Use the custom market template. Only review and end_date are optional columns."
        )
    quotes = _convert(records, _custom_row)
    if len({q.update_date for q in quotes}) > 1:
        raise ValueError("All custom rows must share the same valuation date.")
    as_of, warnings = _dates(quotes, snapshot=False)
    return build_market(quotes, as_of, CUSTOM, warnings)
