"""Independent, fictional portfolios. Strikes are frozen when a book is created."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from xva_core.curves import Market
from xva_core.domain import CSA, Agreement, Book, Credit, Settings, Trade
from xva_core.engine.credit import model_for
from xva_core.pricing import par_rate

PRESETS = {
    "Cross-asset": "A mix of rates and currency hedges under three legal agreements.",
    "Rates": "Opposing tenors leave a curve position across USD and EUR rates.",
    "Rate options": "Sold and bought swaptions, with swaps that offset part of their delta.",
    "Corporate FX": "Staggered EUR cash flows create a sequence of settlement cliffs.",
    "Offset & netting": "Two equal and opposite swaps cancel. Move one to a separate set to break the offset.",
    "Daily margin": "Two-way daily VM and segregated IM against the cross-asset portfolio.",
    "Unsecured": "The same cross-asset trades with no margin and unchanged credit terms.",
}


def preset(name: str, market: Market) -> Book:
    """Coupon and forward offsets are applied to this market's fair quotes only once."""
    if name not in PRESETS:
        raise ValueError("Unknown demo portfolio.")
    model = model_for(market, Settings())
    agreements: tuple[Agreement, ...] = (
        Agreement("AST-01", "Aster Metals"),
        Agreement("LIN-01", "Linden Power", CSA(True, 100_000, 0, 1, 10, 125_000)),
        Agreement("COB-01", "Cobalt Transit", CSA(True, 250_000, 25_000, 5, 12, 0)),
    )

    def leg(
        idx: int,
        owner: int,
        product: Literal["IRS", "FX"],
        ccy: Literal["USD", "EUR"],
        size: float,
        years: float,
        offset: float,
    ) -> Trade:
        a = agreements[owner]
        term = Trade(
            f"{product}-{idx:03d}",
            product,
            a.counterparty,
            a.name,
            ccy,
            abs(size) * 1e6,
            years,
            1.0,
            1 if size > 0 else -1,
        )
        strike = par_rate(term, model) + offset / 10000
        return replace(term, strike=round(strike, 6))

    def option(
        idx: int,
        owner: int,
        kind: Literal["Payer", "Receiver"],
        ccy: Literal["USD", "EUR"],
        size: float,
        expiry: float,
        tenor: float,
        offset: float,
    ) -> Trade:
        swap = replace(leg(idx, owner, "IRS", ccy, size, expiry + tenor, 0), start=expiry)
        strike = par_rate(swap, model) + offset / 10000
        return replace(
            swap, id=f"SWPT-{idx:03d}", product="SWPT", option=kind, strike=round(strike, 6)
        )

    swaps = (
        leg(1, 0, "IRS", "USD", -82, 5, 32),
        leg(2, 0, "IRS", "USD", 24, 3, 10),
        leg(3, 1, "IRS", "EUR", 62, 7, -16),
        leg(4, 1, "IRS", "EUR", -26, 4, -12),
        leg(5, 2, "IRS", "USD", 34, 6, 8),
    )
    forwards = (
        leg(6, 0, "FX", "EUR", -7, 2, 61),
        leg(7, 1, "FX", "EUR", 15, 3, 50),
        leg(8, 2, "FX", "EUR", 9, 1.5, -85),
        leg(9, 2, "FX", "EUR", -6, 1, -22),
    )
    trades: tuple[Trade, ...] = swaps + forwards
    if name == "Rates":
        trades = swaps
    elif name == "Rate options":
        trades = (
            option(1, 0, "Payer", "USD", -40, 1, 5, 50),
            option(2, 1, "Payer", "USD", 60, 1, 5, 25),
            option(3, 2, "Receiver", "EUR", 30, 2, 5, -25),
            option(4, 1, "Receiver", "EUR", -20, 0.5, 10, 0),
            leg(5, 0, "IRS", "USD", 18, 5, 6),
            leg(6, 2, "IRS", "EUR", -12, 7, -4),
        )
    elif name == "Corporate FX":
        trades = forwards + (
            leg(10, 0, "FX", "EUR", -11, 0.5, 19),
            leg(11, 2, "FX", "EUR", 8, 0.75, -25),
        )
    elif name == "Offset & netting":
        first = swaps[0]
        trades = (first, replace(first, id="IRS-002", direction=1))
        agreements = (agreements[0], Agreement("AST-02", first.counterparty))
    elif name in ("Daily margin", "Unsecured"):
        csa = CSA(True, im=100_000) if name == "Daily margin" else CSA()
        agreements = tuple(replace(a, csa=csa) for a in agreements)

    # Private imports have a single reference counterparty. Name-specific bases
    # are explicit assumptions on the synthetic demo only.
    shifts = {"Aster Metals": 24.0, "Linden Power": 0.0, "Cobalt Transit": 9.0}
    credits = tuple(
        (cp, Credit(0 if market.private else shifts[cp]))
        for cp in dict.fromkeys(a.counterparty for a in agreements)
    )
    return Book(name, trades, agreements, credits)


def next_id(book: Book, product: str) -> str:
    ids = {t.id for t in book.trades}
    counter = 1
    while f"{product}-{counter:03d}" in ids:
        counter += 1
    return f"{product}-{counter:03d}"


def ticket_template(book: Book) -> Trade:
    """Default terms before the user chooses the pricing convention and coupon."""
    a = (book.active or book.agreements)[0]
    return Trade(next_id(book, "IRS"), "IRS", a.counterparty, a.name, "USD", 50e6, 5.0, 0.0, 1)


def candidate(book: Book, market: Market, settings: Settings) -> Trade:
    """A five-year USD payer that offsets the first demo name's receiver."""
    t = ticket_template(book)
    return replace(t, strike=par_rate(t, model_for(market, settings)))
