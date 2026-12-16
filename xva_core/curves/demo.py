"""An independently specified market, available without files or network access."""

from __future__ import annotations

import csv
import math
from functools import lru_cache
from io import StringIO

from .market import DEMO, UNITS, Market, Quote, build_market, tenor_years
from .rates import bootstrap_ois

AS_OF = "2026-09-30"
CUSTOM_HEADER = (
    "as_of",
    "family",
    "tenor",
    "swap",
    "value",
    "unit",
    "source",
    "review",
    "end_date",
)


@lru_cache(maxsize=1)
def synthetic_market() -> Market:
    """Construct independent stylized term structures and normal vol grids.

    Quotes are generated directly from smooth shapes, independently of the
    fitted Hull–White parameters. The residual matrices are therefore genuine.
    """
    quotes: list[Quote] = []

    def add(family: str, tenor: str, value: float, swap: str = "") -> None:
        quotes.append(
            Quote(
                family, tenor, swap, value, UNITS[family], "Scenario generator", "Synthetic", AS_OF
            )
        )

    pillars = (
        "1W",
        "1M",
        "3M",
        "6M",
        "9M",
        "1Y",
        "18M",
        "2Y",
        "3Y",
        "4Y",
        "5Y",
        "6Y",
        "7Y",
        "8Y",
        "9Y",
        "10Y",
        "12Y",
        "15Y",
        "20Y",
    )
    times = tuple(map(tenor_years, pillars))
    usd = tuple(
        0.0325 + 0.0090 * math.exp(-t / 1.6) + 0.0065 * (1 - math.exp(-t / 8)) for t in times
    )
    eur = tuple(
        0.0190 + 0.0040 * math.exp(-t / 1.4) + 0.0105 * (1 - math.exp(-t / 9)) for t in times
    )
    for term, d, f in zip(pillars, usd, eur, strict=True):
        add("OIS_USD", term, d)
        add("OIS_EUR", term, f)
    domestic, foreign = bootstrap_ois(times, usd), bootstrap_ois(times, eur)

    spot = 1.105
    add("FX_SPOT", "SPOT", spot)
    for term in ("1M", "3M", "6M", "1Y", "18M", "2Y", "3Y", "5Y", "7Y", "10Y"):
        t = tenor_years(term)
        # A small deterministic spread leaves visible parity residuals.
        outright = spot * foreign.df(t) / domestic.df(t) * math.exp(-0.00045 * t)
        add("FX_FORWARD", term, outright)
        add("FX_VOL", term, 0.098 + 0.016 * (1 - math.exp(-t / 2.0)))
    for term in ("6M", "1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y"):
        t = tenor_years(term)
        add("CDS_CP", term, 0.0058 + 0.0092 * (1 - math.exp(-t / 5)))
        add("CDS_BANK", term, 0.0032 + 0.0055 * (1 - math.exp(-t / 4.7)))
    for family, level, speed in (
        ("SWAPTION_SOFR", 0.0118, 0.038),
        ("SWAPTION_ESTR", 0.0095, 0.044),
    ):
        for expiry in ("6M", "1Y", "2Y", "3Y", "5Y"):
            for tenor in ("1Y", "2Y", "5Y", "10Y"):
                e, t = tenor_years(expiry), tenor_years(tenor)
                shape = math.exp(-speed * (e + t)) * (1.0 + 0.038 * math.sin(e + 0.35 * t))
                add(family, expiry, level * shape, tenor)

    return build_market(tuple(quotes), AS_OF, DEMO)


def custom_template() -> bytes:
    """UTF-8 CSV with independent example values. Never serializes an uploaded market."""
    out = StringIO()
    writer = csv.writer(out)
    writer.writerow(CUSTOM_HEADER)
    for q in synthetic_market().quotes:
        writer.writerow(
            (AS_OF, q.family, q.tenor, q.swap, q.value, q.unit, q.source, "Pending", "")
        )
    return out.getvalue().encode("utf-8")
