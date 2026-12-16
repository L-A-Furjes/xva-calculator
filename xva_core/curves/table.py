"""Bounded in-memory import shared by market and position files."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from io import BytesIO, StringIO
from typing import Any
from zipfile import ZipFile

from openpyxl import load_workbook

_MAX_ROWS = 2_048
_MAX_COLS = 48
_MAX_BYTES = 4 * 1024**2
_MAX_EXPANDED = 24 * 1024**2


class _TableError(ValueError):
    """Validation messages that can safely be displayed to a user."""


def _records(rows: Iterable[Sequence[Any]], first: int) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    headers: list[str] = []
    for line, row in enumerate(rows, start=1):
        if line < first:
            continue
        if line > first + _MAX_ROWS:
            raise _TableError("A table can contain up to 2,048 data rows.")
        cells = [v.strip() if isinstance(v, str) else v for v in row]
        while cells and cells[-1] in (None, ""):
            cells.pop()
        if len(cells) > _MAX_COLS:
            raise _TableError("A table can contain up to 48 columns.")
        if line == first:
            if not cells or any(not isinstance(v, str) or not v for v in cells):
                raise _TableError(
                    f"Provide a non-empty text header for every column in row {first}."
                )
            headers = cells
            if len({h.casefold() for h in headers}) != len(headers):
                raise _TableError("Duplicate column names. Check the header row.")
        elif cells:
            if len(cells) > len(headers):
                raise _TableError(f"Row {line} has data outside the declared columns.")
            cells.extend([None] * (len(headers) - len(cells)))
            result.append({k: None if v == "" else v for k, v in zip(headers, cells, strict=True)})
    if not result:
        raise _TableError("The table contains no observations.")
    return result


def _workbook(data: bytes, sheet: str | None, header_row: int) -> list[dict[str, Any]]:
    with ZipFile(BytesIO(data)) as archive:
        members = archive.infolist()
        names = {m.filename.lower() for m in members}
        if len(members) > 512 or sum(m.file_size for m in members) > _MAX_EXPANDED:
            raise _TableError("Workbook exceeds the 24 MiB expanded size or 512-part limit.")
        if len(names) != len(members) or any(
            n.endswith("vbaproject.bin") or n.startswith("xl/embeddings/") for n in names
        ):
            raise _TableError(
                "Use a plain .xlsx file with unique parts and no macros or embeddings."
            )

    # Use cached values only. Keep the stream local, do not evaluate formulas
    # or open linked files, and never leak file contents through parser errors.
    book = load_workbook(BytesIO(data), read_only=True, data_only=True, keep_links=False)
    try:
        if sheet is not None and sheet not in book.sheetnames:
            raise _TableError(f"Missing worksheet '{sheet}'.")
        tab = book[sheet] if sheet is not None else book.worksheets[0]
        if tab.max_row and tab.max_row > header_row + _MAX_ROWS:
            raise _TableError("A table can contain up to 2,048 data rows.")
        if tab.max_column and tab.max_column > _MAX_COLS:
            raise _TableError("A table can contain up to 48 columns.")
        # Some writers omit or understate the worksheet dimensions.
        tab.reset_dimensions()
        return _records(tab.iter_rows(values_only=True), header_row)
    finally:
        book.close()


def read_table(data: bytes, sheet: str | None = None, header_row: int = 1) -> list[dict[str, Any]]:
    """Read UTF-8 CSV or .xlsx bytes with typed Excel cells and None for blanks.

    The header is one-based. The first worksheet is selected by default. Flat
    files are comma-delimited. Each call is isolated and retains no uploaded data.
    """
    if not data or len(data) > _MAX_BYTES:
        raise ValueError("Provide a non-empty CSV or .xlsx file up to 4 MiB.")
    if not 1 <= header_row <= 100:
        raise ValueError("The header must be in rows 1 to 100.")
    try:
        if data.startswith(b"PK"):
            return _workbook(data, sheet, header_row)
        text = data.decode("utf-8-sig")
        if "\x00" in text:
            raise _TableError("CSV input must be UTF-8 without null characters.")
        return _records(csv.reader(StringIO(text, newline=""), strict=True), header_row)
    except _TableError:
        raise
    except Exception:
        # XML parsers and ZIP readers expose different exception families. Do
        # not include raw exception text, which may contain a private cell.
        raise ValueError("Cannot read this file. Supply a valid .xlsx or a UTF-8 CSV.") from None
