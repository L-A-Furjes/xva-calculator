"""Common-scenario pre-trade comparison and verified all-in pricing."""

from dataclasses import replace

import streamlit as st

from xva_app import charts
from xva_app.controls import ticket
from xva_app.design import (
    Metric,
    cell,
    fmt,
    money,
    note,
    offer,
    palette,
    quote,
    signed,
    stats,
    table,
    title,
    usd,
)
from xva_app.state import Workspace, update
from xva_core.deal import Deal, incremental, solve_quote
from xva_core.portfolios import ticket_template


def ticket_summary(d: Deal) -> None:
    shift = f"{fmt(d.shift, '+.2f')} {d.unit}"
    stats(
        Metric(
            "Incremental xVA",
            usd(d.delta.total, full=True, signed=True),
            f"SE {usd(d.uncertainty.se, full=True)} · paired",
            signed(d.delta.total),
        ),
        Metric("Clean value", usd(d.clean, full=True), "Trade alone"),
        Metric("Adjusted value", usd(d.adjusted, full=True), "Clean + incremental"),
        Metric(
            "Standalone xVA",
            usd(d.standalone.xva.total, full=True, signed=True),
            "No existing trades",
        ),
        Metric("Indicative all-in", offer(d.quote, d.trade.product), shift + " vs fair", "accent"),
        hero=True,
    )


def comparison(ws: Workspace, d: Deal) -> None:
    p = palette()
    with st.container(horizontal=True, vertical_alignment="center"):
        title("Portfolio exposure")
        metric = st.segmented_control(
            "Profile",
            ["PFE 95%", "EPE", "ENE"],
            default="PFE 95%",
            label_visibility="collapsed",
            required=True,
            key="filter-deal",
        )
    attr = {"PFE 95%": "pfe95", "EPE": "epe", "ENE": "ene"}[metric]
    curves = [
        ("After", getattr(d.after.profile, attr), p.teal),
        ("Before", getattr(d.before.profile, attr), p.soft),
    ]
    # The solver's result makes the panel beside this one taller.
    height = 203 if ws.solution is None else 285
    fig = charts.compare(d.before.profile.times, curves, height=height, area=True)
    charts.render(
        fig,
        "deal-profile",
        "Proposed and existing portfolio " + metric + " on common paths.",
        private=ws.restricted,
    )
    st.html(
        f'<div class="x-insights"><span><b>{usd(d.peak_change, signed=True)}</b> Δ peak PFE 95%</span>'
        f"<span><b>{usd(d.ead_change, signed=True)}</b> Δ SA-CCR EAD</span></div>"
    )


def all_in(ws: Workspace, d: Deal) -> None:
    product = d.trade.product
    title("Break-even quote", tag="Bank side")
    option = product == "SWPT"
    unit = {"IRS": "Fixed rate", "SWPT": "Premium", "FX": "USD per EUR"}[product]
    table(
        ["Indicative", unit],
        [
            ("Strike" if option else "Ticket", quote(d.trade.strike, product)),
            ("Fair", offer(d.fair, product)),
            (
                {"IRS": "PV per bp", "SWPT": "1 bp of notional", "FX": "PV per pip"}[product],
                usd(d.pv01, full=True),
            ),
            ("All-in", cell(offer(d.quote, product), "accent")),
        ],
        total=True,
    )
    if option:
        note(
            f"The bank {'pays' if d.trade.direction == 1 else 'asks'} at "
            f"{'most' if d.trade.direction == 1 else 'least'} {usd(d.quote * d.pv01 * 1e4, full=True)}. "
            "A premium settles today and leaves the exposure unchanged, so this quote needs no further solve."
        )
        return
    if ws.solution is None:
        if st.button(
            "Solve with repricing", key="root-find", width="stretch", icon=":material/functions:"
        ):
            try:
                with st.spinner("Repricing at the trial strikes…"):
                    ws.solution = solve_quote(d)
            except ValueError as exc:
                note(str(exc), "warn")
        else:
            note("The indicative quote holds xVA at the ticket strike.")
    if ws.solution is not None:
        s = ws.solution
        note(
            f"Solved {quote(s.quote, product)}  ·  {fmt(s.shift, '+.3f')} {d.unit} vs fair", "info"
        )
        note(f"{s.iterations} repricings · USD {abs(s.residual):,.3f} absolute residual")
        if st.button("Use solved strike", key="use-solved", width="stretch"):
            st.session_state["proposed_strike"] = (ws.revision, replace(d.trade, strike=s.quote))
            st.session_state["ticket_serial"] = st.session_state.get("ticket_serial", 0) + 1
            st.rerun()


def detail(d: Deal) -> None:
    title("Where the value changes", tag="Signed USD")
    rows = []
    for name in (*d.delta.items(), "Total"):
        attr = name.lower()
        values = [getattr(x, attr) for x in (d.standalone.xva, d.before.xva, d.after.xva, d.delta)]
        rows.append(
            (
                name,
                *[usd(v, full=True) for v in values[:3]],
                money(values[-1]),
                money(values[-1] - values[0]),
            )
        )
    table(
        ["Adjustment", "Standalone", "Before", "After", "Incremental", "Δ vs standalone"],
        rows,
        total=True,
    )
    note(
        f"Unsecured CVA netting benefit {usd(d.netting_benefit, full=True, signed=True)}. "
        f"Across all components, sharing the set changes the ticket by {usd(d.benefit, full=True, signed=True)} "
        "relative to a separate position under the same terms.",
        "rule",
    )


def conventions(d: Deal) -> None:
    with st.expander("Quote conventions and simulation details"):
        side, opposite, unit = {
            "IRS": ("pays fixed", "receives fixed", "one basis point in the fixed coupon"),
            "SWPT": ("buys the option", "sells it", "one basis point of notional in the premium"),
            "FX": ("buys EUR", "sells EUR", "one pip in USD per EUR"),
        }[d.trade.product]
        note(
            f"All values are from the bank’s perspective. A positive ΔxVA adds value. "
            f"The bank {side} for sign +1 and {opposite} for sign −1. "
            f"PV01 is the magnitude of the clean value change for {unit}."
        )
        st.latex(
            r"K_{\rm ind}=K_{\rm fair}+10^{-4}\,s\,\frac{\mathrm{xVA}_{\rm after}-\mathrm{xVA}_{\rm before}}{\mathrm{PV01}}"
        )
        solved = (
            "Clean value excludes the premium. "
            if d.trade.product == "SWPT"
            else "The solver reprices the portfolio until clean trade PV plus incremental xVA is zero within tolerance. "
        )
        note(
            solved
            + "KVA and liquidity charges reflect internal assumptions. Neither sales margin nor execution costs are included."
        )
        lo, hi = d.uncertainty.lower, d.uncertainty.upper
        note(
            f"Common grid {d.before.run_id} · {d.uncertainty.pairs:,} independent antithetic pairs. "
            f"Paired 95% interval for ΔxVA from {usd(lo, full=True)} to {usd(hi, full=True)}. "
            "This measures sampling uncertainty at fixed model parameters."
        )


def dealing(ws: Workspace) -> None:
    with st.container(key="ticket-layout"):
        summary = st.container(key="deal-summary")
        inputs = st.container(key="panel-ticket")
        chart = st.container(key="panel-deal-chart", height="stretch")
        price = st.container(key="panel-deal-quote", height="stretch")
        breakdown = st.container(key="deal-detail")
    with inputs:
        title("Deal ticket", tag="Pre-trade")
        previous = ws.deal
        if previous:
            prior, original = previous.before.book, previous.trade
        elif ws.draft:
            prior, original = ws.draft
        else:
            prior, original = ws.book, ticket_template(ws.book)
        at_market = ws.ticket_at_par
        if "proposed_strike" in st.session_state:
            revision, edited = st.session_state.pop("proposed_strike")
            if revision == ws.revision:
                original = edited
                at_market = False
        key = f"ticket-{ws.ticket_revision}-{st.session_state.get('ticket_serial', 0)}"
        try:
            trade, base, lock = ticket(
                ws,
                original,
                key,
                previous=prior,
                at_market=at_market,
                remembered=ws.tickets,
            )
            if previous is None or trade != previous.trade or base != previous.before.book:
                with st.spinner("Repricing on common paths…"):
                    ws.deal = incremental(base, trade, ws.market, ws.settings)
                    ws.solution = None
                    ws.draft = (base, trade)
                    st.session_state.pop("package", None)
            d = ws.deal
            assert d is not None
            ws.tickets[trade.product] = trade
            ws.ticket_at_par = lock
            ws.ticket_error = False
        except (ValueError, ArithmeticError) as exc:
            ws.ticket_error = True
            st.session_state.pop("package", None)
            with summary:
                title("Ticket requires attention")
                note(str(exc), "warn")
                note(
                    "The portfolio is unchanged. Export includes only a successfully priced ticket."
                )
            return
        if base != ws.book:
            note(
                "Pricing uses the revised terms for all affected trades. Adding the ticket also applies those terms.",
                "warn",
            )
        if len(ws.book.trades) >= 100:
            note("The portfolio limit is 100 trades. Remove a position before booking.", "warn")
        if st.button(
            "Add to portfolio",
            disabled=len(ws.book.trades) >= 100,
            type="primary",
            icon=":material/add:",
            width="stretch",
            key="book-ticket",
        ):
            update(ws, book=d.after.book, message=f"{trade.id} added to {ws.book.name}")
        note(f"Ticket {trade.id} · changes reprice automatically")
    with summary:
        ticket_summary(d)
        if d.before.run_id != ws.result.run_id or base != ws.book:
            note(
                "The comparison revalues the existing book on the ticket’s dates and terms. Its starting value may differ from Overview.",
                "warn",
            )
    with price:
        all_in(ws, d)
    with chart:
        comparison(ws, d)
    with breakdown:
        with st.container(key="panel-deal-breakdown"):
            detail(d)
        conventions(d)
