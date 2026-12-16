"""Trade blotter, portfolio imports, legal terms and desk aggregations."""

from collections import defaultdict
from dataclasses import replace
from math import fsum

import streamlit as st

from xva_app.controls import csa_name, terms_editor, ticket
from xva_app.design import (
    Metric,
    bar,
    cell,
    fmt,
    head,
    life,
    money,
    note,
    pct,
    quote,
    stats,
    table,
    tenor,
    title,
    usd,
)
from xva_app.state import Workspace, local_enabled, update
from xva_core.curves import synthetic_market
from xva_core.domain import PRODUCTS, Trade
from xva_core.engine.credit import model_for
from xva_core.portfolios import next_id, ticket_template
from xva_core.pricing import clean_pv
from xva_core.storage import import_book, load_scenario, portfolio_csv


@st.dialog("Trade details")
def edit(ws: Workspace, trade: Trade, mode: str) -> None:
    creating = mode != "Edit"
    if mode == "Duplicate":
        trade = replace(trade, id=next_id(ws.book, trade.product))
    key = f"record-{mode}-{ws.revision}-{trade.id}"
    try:
        proposal, book, _ = ticket(ws, trade, key, editable_id=True, at_market=mode == "New")
        clean = clean_pv(proposal, model_for(ws.market, ws.settings))
        note(f"Clean present value {usd(clean, full=True)} · bank perspective", "info")
        if book != ws.book:
            note("The new terms will apply to all affected trades.", "warn")
        if st.button(
            "Add trade" if creating else "Save changes",
            type="primary",
            key="save-record",
            width="stretch",
        ):
            updated = book.with_trade(proposal, replace_id=None if creating else trade.id)
            update(ws, book=updated, message=f"{proposal.id} saved")
    except (ValueError, ArithmeticError) as exc:
        note(str(exc), "warn")


@st.dialog("Remove a position")
def remove(ws: Workspace, trade: Trade) -> None:
    title(trade.id, trade.counterparty + " · " + trade.netting_set)
    note(
        f"Remove this {life(trade)} {trade.currency} {trade.product} and rerun the portfolio? "
        "Close this panel to keep the position."
    )
    if st.button("Confirm removal", type="primary", icon=":material/delete:"):
        remaining = tuple(t for t in ws.book.trades if t.id != trade.id)
        update(ws, book=replace(ws.book, trades=remaining), message=f"{trade.id} removed")


@st.dialog("Import positions", width="large")
def upload(ws: Workspace) -> None:
    if not local_enabled():
        note("File imports require the local setup.", "warn")
        return
    note(
        "Use fictional or approved inputs only. Files are sent to the server for valuation. "
        "Never upload a proprietary market workbook here.",
        "warn",
    )
    sample = "Portfolio report"
    mode = st.segmented_control(
        "File layout",
        ["Trade table", sample, "Saved scenario"],
        default="Trade table",
        required=True,
    )
    if mode == sample:
        formats = ["xlsx"]
        note("Select an exported workbook. The Portfolio worksheet starts on row 5.")
    elif mode == "Saved scenario":
        formats = ["json"]
        note("Restore the synthetic market, book and simulation settings from this version.")
    else:
        formats = ["csv", "xlsx"]
        note(
            "Use the first worksheet or a UTF-8 CSV with headers on row 1. "
            "Notional is in currency units, the fixed coupon and recovery are decimals. "
            "Maturities are years, the CDS shift is in bp and margin amounts are USD."
        )
        if not ws.restricted:
            st.download_button(
                "Download portfolio template",
                portfolio_csv(ws.book),
                "portfolio.csv",
                "text/csv",
                on_click="ignore",
            )
    uploaded = st.file_uploader("Portfolio file", type=formats, key="positions-" + str(mode))
    if uploaded is None:
        return
    try:
        settings, market = ws.settings, ws.market
        if mode == "Saved scenario":
            market = synthetic_market()
            book, settings = load_scenario(uploaded.getvalue(), market)
        else:
            book = import_book(
                uploaded.getvalue(),
                sheet="Portfolio" if mode == sample else None,
                header_row=5 if mode == sample else 1,
            )
        title(
            "Import preview",
            f"{len(book.trades)} trades · {len(book.active)} active agreements · {len(book.credits)} names",
        )
        table(
            ["ID", "Product", "Counterparty", "Size", "Maturity"],
            [
                (
                    t.id,
                    t.product,
                    t.counterparty,
                    f"{t.notional:,.2f} {t.currency}",
                    life(t),
                )
                for t in book.trades
            ],
            left=(0, 1, 2),
            height=212,
        )
        note("Applying this import replaces all current positions.")
        if st.button("Replace portfolio", type="primary"):
            update(
                ws,
                book=book,
                market=market,
                settings=settings,
                historical=False if mode == "Saved scenario" else None,
                message="Import complete",
            )
    except (ValueError, ArithmeticError) as exc:
        note(str(exc), "warn")


def positions(ws: Workspace) -> None:
    book = ws.book
    r = ws.result
    with st.container(key="panel-blotter"):
        with st.container(horizontal=True, vertical_alignment="center"):
            title("Open positions")
            group = st.segmented_control(
                "Instrument",
                ["All", *PRODUCTS],
                default="All",
                required=True,
                key="filter-product",
                label_visibility="collapsed",
            )
            search = (
                st.text_input(
                    "Filter positions",
                    placeholder="Trade ID, name or set",
                    icon=":material/search:",
                    label_visibility="collapsed",
                    width=240,
                    max_chars=48,
                    key="search-book",
                )
                .strip()
                .casefold()
            )
        trades = [
            t
            for t in book.trades
            if (group == "All" or t.product == group)
            and search in (t.id + " " + t.counterparty + " " + t.netting_set).casefold()
        ]
        if not trades:
            note("No positions match both filters. Choose All or clear the search.")
            return
        selected = st.session_state.get("select-trade", "")
        rows = [
            (
                cell(t.id, "accent" if t.id == selected else ""),
                t.product,
                t.counterparty,
                t.netting_set,
                t.side,
                f"{t.notional / 1e6:,.3f} {t.currency}",
                life(t),
                quote(t.strike, t.product),
                money(r.trades[t.id].clean),
                usd(r.trades[t.id].average),
                usd(r.trades[t.id].standalone_cva, full=True),
            )
            for t in trades
        ]
        table(
            [
                "Trade ID",
                "Type",
                "Counterparty",
                "Set",
                "Bank side",
                "Size (m)",
                "Term",
                "Strike",
                "Clean MTM",
                "Avg EPE",
                "Solo CVA",
            ],
            rows,
            left=(0, 1, 2, 3, 4),
            height=465,
        )
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            trade_id = st.selectbox(
                "Trade to manage",
                [t.id for t in trades],
                key="select-trade",
                width=168,
                label_visibility="collapsed",
            )
            t = next(t for t in trades if t.id == trade_id)
            if st.button("Edit", icon=":material/edit:", key="edit-trade"):
                edit(ws, t, "Edit")
            if st.button("Duplicate", icon=":material/content_copy:", key="duplicate-trade"):
                edit(ws, t, "Duplicate")
            if st.button(
                "Remove",
                icon=":material/delete:",
                key="remove-trade",
                disabled=len(book.trades) < 2,
                help="Keep at least one instrument in the book.",
            ):
                remove(ws, t)
            if not ws.restricted:
                st.download_button(
                    "Portfolio CSV",
                    portfolio_csv(book),
                    "portfolio.csv",
                    "text/csv",
                    icon=":material/download:",
                    on_click="ignore",
                )
        note(
            "Solo CVA and average EPE are measured before margin and netting. Each position is repriced in USD. "
            "FX notionals are in EUR and strikes in USD per EUR. A swaption shows its expiry, then the tenor of its swap."
        )


def agreements(ws: Workspace) -> None:
    book = ws.book
    left, right = st.columns([1.55, 1])
    with left, st.container(key="panel-legal"):
        title(
            "Netting sets",
            "Each agreement belongs to one counterparty. Inactive sets stay available for new positions.",
        )
        rows = []
        for a in book.agreements:
            credit = dict(book.credits)[a.counterparty]
            count = len(book.for_set(a.name))
            rows.append(
                (
                    cell(a.name, "", a.counterparty),
                    count,
                    csa_name(a.csa),
                    fmt(credit.spread_bp, "+.1f"),
                    pct(credit.recovery, 1),
                )
            )
        table(
            ["Set / owner", "Trades", "Collateral", "CDS Δ bp", "Recovery"],
            rows,
            left=(0, 2),
            height=345,
        )
        title("Current economics", tag="Active sets")
        table(
            ["Set", "Avg EPE", "CVA", "Total xVA", "EAD"],
            [
                (
                    k,
                    usd(s.profile.average),
                    money(s.xva.cva),
                    money(s.xva.total),
                    usd(s.capital.ead),
                )
                for k, s in ws.result.sets.items()
            ],
            height=295,
        )
    with right, st.container(key="panel-agreement-editor"):
        title("Edit an agreement", tag="Book terms")
        key = st.selectbox("Agreement", [s.name for s in book.agreements], key="manage-agreement")
        a = book.agreement(key)
        try:
            agreement, credit = terms_editor(
                ws, a, dict(book.credits)[a.counterparty], f"legal-{ws.revision}-{a.name}"
            )
            if st.button("Apply terms and run", type="primary", width="stretch"):
                update(ws, book=book.with_terms(agreement, credit), message=f"{a.name} updated")
        except ValueError as exc:
            note(str(exc), "warn")


def breakdown(ws: Workspace) -> None:
    r = ws.result
    with st.container(key="panel-aggregate"):
        with st.container(horizontal=True, vertical_alignment="center"):
            title("Portfolio composition")
            group = st.selectbox(
                "Group by",
                ["Counterparty", "Product", "Currency", "Netting set"],
                width=190,
                label_visibility="collapsed",
                key="aggregate-by",
            )
        attr = {
            "Counterparty": "counterparty",
            "Product": "product",
            "Currency": "currency",
            "Netting set": "netting_set",
        }[group]
        buckets: dict[str, list[Trade]] = defaultdict(list)
        for t in ws.book.trades:
            buckets[getattr(t, attr)].append(t)
        rows = []
        for name, group_trades in buckets.items():
            size = fsum(t.usd_notional(ws.market.spot) for t in group_trades)
            clean = fsum(r.trades[t.id].clean for t in group_trades)
            solo = fsum(r.trades[t.id].standalone_cva for t in group_trades)
            rows.append(
                (
                    name,
                    len(group_trades),
                    usd(size),
                    bar(size / r.notional),
                    tenor(max(t.maturity for t in group_trades)),
                    money(clean),
                    money(solo),
                    size,
                )
            )
        rows.sort(key=lambda x: x[-1], reverse=True)
        table(
            [group, "Trades", "Gross notional", "Share", "Longest", "Clean MTM", "Solo CVA"],
            [row[:-1] for row in rows],
            height=438,
        )
        note(
            "Gross notionals use spot FX. Solo CVA is the sum of unsecured standalone charges. "
            "Only a full legal netting set has a directly additive share of portfolio xVA.",
            "rule",
        )


def portfolio(ws: Workspace) -> None:
    r = ws.result
    with st.container(horizontal=True, vertical_alignment="center"):
        head(
            "Portfolio",
            "Trade inventory and legal terms in the current session."
            if local_enabled()
            else "Synthetic demo · Use fictional positions and counterparties only.",
        )
        if local_enabled() and st.button(
            "Import", icon=":material/upload:", key="import-positions"
        ):
            upload(ws)
        if st.button("New trade", icon=":material/add:", type="primary", key="new-trade"):
            edit(ws, ticket_template(ws.book), "New")
    stats(
        Metric("Gross notional", usd(r.notional), "USD equivalent", "accent"),
        Metric("Clean MTM", usd(r.clean, full=True), f"{len(r.trades)} positions"),
        Metric("Counterparties", str(len(r.names)), f"{len(r.sets)} active sets"),
        Metric(
            "Margined sets",
            f"{sum(s.csa.margined for s in ws.book.active)} / {len(r.sets)}",
            "Two-way VM",
        ),
        Metric(
            "Longest maturity",
            tenor(max(t.maturity for t in ws.book.trades)),
            "From valuation date",
        ),
    )
    views = {"Positions": positions, "Agreements": agreements, "Breakdown": breakdown}
    section = st.pills(
        "Portfolio view",
        views.keys(),
        default="Positions",
        required=True,
        label_visibility="collapsed",
        key="book-view",
    )
    views[section](ws)
