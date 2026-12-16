"""One immutable valuation snapshot per session. Commit changes only after success."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from time import perf_counter

import streamlit as st

from xva_core.curves import Market, synthetic_market
from xva_core.deal import Deal, Solution, incremental
from xva_core.diagnostics import TradeContribution, WrongWay
from xva_core.domain import Book, Settings, Trade
from xva_core.engine.grid import grid_for
from xva_core.engine.results import Result
from xva_core.engine.valuation import value
from xva_core.portfolios import candidate, preset
from xva_core.risk import Impact, Shock


def local_enabled() -> bool:
    """An explicit local opt-in and a loopback listener are both required."""
    return st.get_option("server.address") in ("127.0.0.1", "::1", "localhost") and bool(
        os.environ.get("XVA_SNAPSHOT_PATH") or os.environ.get("XVA_LOCAL_MARKET") == "1"
    )


VIEWS = (
    "Overview",
    "Portfolio",
    "Deal pricing",
    "Exposure",
    "xVA",
    "Risk & stress",
    "Market data",
    "SA-CCR",
    "Methods",
)


@dataclass
class Workspace:
    book: Book
    market: Market
    settings: Settings
    result: Result
    elapsed: float
    deal: Deal | None = None
    solution: Solution | None = None
    ticket_error: bool = False
    ticket_revision: int = 0
    ticket_at_par: bool = True
    draft: tuple[Book, Trade] | None = None
    tickets: dict[str, Trade] = field(default_factory=dict)
    stresses: tuple[Impact, ...] = ()
    sensitivities: tuple[Impact, ...] = ()
    buckets: dict[str, tuple[Impact, ...]] = field(default_factory=dict)
    failures: dict[str, tuple[str, ...]] = field(default_factory=dict)
    scenario: Impact | None = None
    shock: Shock | None = None
    wwr: WrongWay | None = None
    contributions: dict[str, TradeContribution] = field(default_factory=dict)
    comparison: tuple[Result, ...] = ()
    historical: bool = False
    revision: int = 0

    @property
    def restricted(self) -> bool:
        return self.market.private or self.historical


@st.cache_data(show_spinner=False, max_entries=1)
def _demo() -> Workspace:
    """Only public, deterministic synthetic inputs are shared across sessions."""
    start = perf_counter()
    market = synthetic_market()
    book = preset("Cross-asset", market)
    settings = Settings()
    d = incremental(book, candidate(book, market, settings), market, settings)
    return Workspace(book, market, settings, d.before, perf_counter() - start, d)


def current() -> Workspace:
    if not isinstance(st.session_state.get("desk"), Workspace):
        if "desk" in st.session_state:
            # The app was updated while this session was open.
            st.session_state.clear()
            st.session_state["notice"] = "The app was updated and the demo portfolio reloaded."
        with st.spinner("Valuing the cross-asset portfolio…"):
            st.session_state["desk"] = _demo()
    return st.session_state["desk"]


def reopen() -> None:
    """Return to the opening example with untouched ticket controls."""
    st.session_state["desk"] = _demo()
    st.session_state["ticket_serial"] = st.session_state.get("ticket_serial", 0) + 1
    for key in ("package", "proposed_strike"):
        st.session_state.pop(key, None)


def navigate(page: str) -> None:
    st.session_state["view"] = page


def commit(
    ws: Workspace,
    *,
    book: Book | None = None,
    market: Market | None = None,
    settings: Settings | None = None,
    historical: bool | None = None,
) -> Workspace:
    """Discard dependent analyses and stale exports atomically on repricing."""
    preserve = market is None and book is None
    market = market or ws.market
    book = book or ws.book
    if len(book.trades) > 100:
        raise ValueError("This application supports up to 100 portfolio positions.")
    settings = settings or ws.settings
    start = perf_counter()
    # A pure settings change retains the last valid proposed contract and
    # legal terms. Replacing the market or blotter starts a new proposal.
    draft = None
    if preserve:
        draft = (ws.deal.before.book, ws.deal.trade) if ws.deal else ws.draft
    result = None
    proposal = None
    if st.session_state.get("view") in ("Overview", "Deal pricing"):
        try:
            terms, ticket = draft if draft else (book, candidate(book, market, settings))
            proposal = incremental(terms, ticket, market, settings)
            if terms == book:
                base = grid_for((book,), settings, market.cpty.times + market.bank.times)
                if base.fingerprint(settings) == proposal.before.run_id:
                    result = proposal.before
        except (ValueError, ArithmeticError):
            # A long ticket may exceed the common-grid budget even if the
            # portfolio fits. Let the ticket editor surface that restriction.
            proposal = None
    if result is None:
        result = value(book, market, settings)
    out = Workspace(
        book,
        market,
        settings,
        result,
        perf_counter() - start,
        deal=proposal,
        draft=draft,
        tickets=ws.tickets if preserve else {},
        ticket_revision=ws.ticket_revision if preserve else ws.revision + 1,
        ticket_error=preserve and ws.ticket_error,
        ticket_at_par=ws.ticket_at_par if preserve else True,
        historical=ws.historical if historical is None else historical,
        revision=ws.revision + 1,
    )
    st.session_state["desk"] = out
    st.session_state.pop("package", None)
    return out


def update(
    ws: Workspace,
    *,
    book: Book | None = None,
    market: Market | None = None,
    settings: Settings | None = None,
    historical: bool | None = None,
    message: str = "Portfolio updated",
) -> None:
    try:
        with st.spinner("Repricing positions and credit curves…"):
            commit(ws, book=book, market=market, settings=settings, historical=historical)
    except (ValueError, ArithmeticError) as exc:
        st.error(f"No changes applied. {exc}")
        return
    st.session_state["notice"] = message
    st.rerun()


def get_deal(ws: Workspace) -> Deal:
    if ws.deal is None:
        with st.spinner("Comparing the ticket on common paths…"):
            terms, proposal = (
                ws.draft if ws.draft else (ws.book, candidate(ws.book, ws.market, ws.settings))
            )
            ws.deal = incremental(terms, proposal, ws.market, ws.settings)
    return ws.deal
