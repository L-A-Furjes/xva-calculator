"""Strict local portfolio I/O. Only synthetic scenarios can leave as replay files."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, fields
from io import StringIO
from typing import Any

from xva_core import __version__
from xva_core.curves import Market, read_table, synthetic_market
from xva_core.domain import CSA, Agreement, Book, Credit, Settings, Trade

SCHEMA = "xva-scenario/2"
TRADE_FIELDS = tuple(field.name for field in fields(Trade))
CSA_FIELDS = tuple(field.name for field in fields(CSA))
CREDIT_FIELDS = ("spread_bp", "recovery")
HEADERS = TRADE_FIELDS + CSA_FIELDS + CREDIT_FIELDS
# Blank for swaps and forwards, and absent from files saved before version 2.1.
_OPTIONAL = {"option"}


def portfolio_csv(book: Book) -> bytes:
    """Repeat set and name terms explicitly to allow a complete round trip."""
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=HEADERS)
    writer.writeheader()
    for t in book.trades:
        writer.writerow(
            {
                **asdict(t),
                **asdict(book.agreement(t.netting_set).csa),
                **asdict(dict(book.credits)[t.counterparty]),
            }
        )
    return stream.getvalue().encode("utf-8")


def _number(val: Any) -> float:
    if val is None or isinstance(val, bool):
        raise ValueError("A required number is missing or invalid.")
    return float(val)


def _integer(val: Any) -> int:
    x = _number(val)
    if not x.is_integer():
        raise ValueError("Expected an integer.")
    return int(x)


def _boolean(val: Any) -> bool:
    if str(val).lower() not in ("true", "false", "1", "0"):
        raise ValueError("Set margined to true or false.")
    return str(val).lower() in ("true", "1")


def import_book(data: bytes, sheet: str | None = None, header_row: int = 1) -> Book:
    """Accept an Excel table or the same UTF-8 CSV schema. Reject partial imports."""
    records = read_table(data, sheet=sheet, header_row=header_row)
    if not records or len(records) > 100:
        raise ValueError("Supply a portfolio with 1 to 100 trades.")
    if set(records[0]) | _OPTIONAL != set(HEADERS):
        raise ValueError("Check column names against the downloadable portfolio template.")
    agreements: dict[str, Agreement] = {}
    names: dict[str, Credit] = {}
    trades = []
    for row, r in enumerate(records, start=header_row + 1):
        try:
            if any(r[field] is None for field in HEADERS if field not in _OPTIONAL):
                raise ValueError("Every portfolio column except option is required.")
            t = Trade(
                id=str(r["id"]),
                product=r["product"],
                currency=r["currency"],
                counterparty=r["counterparty"],
                netting_set=r["netting_set"],
                notional=_number(r["notional"]),
                maturity=_number(r["maturity"]),
                strike=_number(r["strike"]),
                direction=_integer(r["direction"]),
                frequency=_number(r["frequency"]),
                start=_number(r["start"]),
                option=r.get("option") or "",
            )
            csa = CSA(
                _boolean(r["margined"]),
                _number(r["threshold"]),
                _number(r["mta"]),
                _integer(r["frequency_days"]),
                _integer(r["mpor_days"]),
                _number(r["im"]),
            )
            credit = Credit(_number(r["spread_bp"]), _number(r["recovery"]))
            agreement = Agreement(t.netting_set, t.counterparty, csa)
            if agreements.setdefault(t.netting_set, agreement) != agreement:
                raise ValueError("Inconsistent counterparty or CSA within a netting set.")
            if names.setdefault(t.counterparty, credit) != credit:
                raise ValueError("Inconsistent credit terms for the same counterparty.")
            trades.append(t)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Portfolio row {row} is invalid. {exc}") from exc
    return Book(
        "Imported portfolio", tuple(trades), tuple(agreements.values()), tuple(names.items())
    )


_REPLAY_LIMIT = 512 * 1024


def _check_limits(book: Book, settings: Settings) -> None:
    if not 1 <= len(book.trades) <= 100:
        raise ValueError("A portable scenario requires 1 to 100 positions.")
    if settings.paths > 16384 or settings.steps_per_year > 52:
        raise ValueError("Use at most 16,384 paths and 52 exposure intervals per year.")


def _record(obj: Any, record: type[Any]) -> dict[str, Any]:
    """Every economic field must be explicit, including fields with Python defaults."""
    if not isinstance(obj, dict) or set(obj) != {f.name for f in fields(record)}:
        raise ValueError(f"Check the complete field list for {record.__name__}.")
    return obj


def scenario_json(book: Book, settings: Settings, market: Market) -> bytes:
    """Quote data never enters the portable replay format."""
    if market.private or market != synthetic_market():
        raise ValueError("Portable scenarios require the original, unshocked synthetic market.")
    _check_limits(book, settings)
    blob = json.dumps(
        {
            "schema": SCHEMA,
            "version": __version__,
            "source": market.source,
            "as_of": market.as_of,
            "book": asdict(book),
            "settings": asdict(settings),
        },
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
    ).encode("utf-8")
    if len(blob) > _REPLAY_LIMIT:
        raise ValueError("The saved scenario exceeds 512 KiB.")
    return blob


def _unique(values: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(dict(values)) != len(values):
        raise ValueError("Duplicate JSON fields are ambiguous.")
    return dict(values)


def load_scenario(data: bytes, synthetic: Market) -> tuple[Book, Settings]:
    if len(data) > _REPLAY_LIMIT:
        raise ValueError("Use a scenario file smaller than 512 KiB.")
    try:
        payload = json.loads(data, object_pairs_hook=_unique)
        if (
            not isinstance(payload, dict)
            or synthetic.private
            or synthetic != synthetic_market()
            or set(payload) != {"schema", "version", "source", "as_of", "book", "settings"}
            or payload["schema"] != SCHEMA
            or payload["version"] != __version__
            or payload["source"] != synthetic.source
            or payload["as_of"] != synthetic.as_of
        ):
            raise ValueError("Use a compatible synthetic scenario exported by this version.")
        b = _record(payload["book"], Book)
        if not all(isinstance(b[k], list) for k in ("trades", "agreements", "credits")):
            raise ValueError(
                "The saved portfolio requires lists of trades, agreements and credits."
            )
        if not 1 <= len(b["trades"]) <= 100:
            raise ValueError("The saved portfolio is missing or too large.")
        book = Book(
            b["name"],
            tuple(Trade(**_record(t, Trade)) for t in b["trades"]),
            tuple(
                Agreement(a["name"], a["counterparty"], CSA(**_record(a["csa"], CSA)))
                for a in (_record(x, Agreement) for x in b["agreements"])
            ),
            tuple((name, Credit(**_record(credit, Credit))) for name, credit in b["credits"]),
        )
        settings = Settings(**_record(payload["settings"], Settings))
        _check_limits(book, settings)
        return book, settings
    except (TypeError, KeyError, UnicodeError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("Cannot load this file. Select a valid scenario JSON.") from exc


def profile_csv(result: Any) -> bytes:
    if result.market.private:
        raise ValueError("Only synthetic profiles may be exported.")
    out = StringIO()
    writer = csv.writer(out)
    writer.writerow(
        [
            "years",
            "epe_usd",
            "ene_signed_usd",
            "pfe95_usd",
            "pfe99_usd",
            "ee_se_usd",
            "unsecured_epe_usd",
            "unsecured_pfe95_usd",
            "gross_epe_usd",
        ]
    )
    p = result.profile
    writer.writerows(
        zip(
            p.times,
            p.epe,
            p.ene,
            p.pfe95,
            p.pfe99,
            p.ee_se,
            result.unsecured.epe,
            result.unsecured.pfe95,
            result.gross.epe,
            strict=True,
        )
    )
    return out.getvalue().encode("utf-8")
