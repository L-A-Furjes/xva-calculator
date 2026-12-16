"""Common ticket and legal terms editors. Display units are converted at this boundary."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import isnan
from typing import Any, Literal, cast

import streamlit as st

from xva_app.design import fmt, life, note, offer, pct, quote, title, usd
from xva_app.state import Workspace
from xva_core.domain import CSA, Agreement, Book, Credit, Trade
from xva_core.engine.credit import model_for
from xva_core.portfolios import next_id
from xva_core.pricing import implied_vol, par_rate, premium


def csa_name(csa: CSA) -> str:
    if not csa.margined:
        return "Unsecured"
    clock = "Daily" if csa.frequency_days == 1 else f"Every {csa.frequency_days}d"
    return f"{clock} VM · {csa.mpor_days}d MPOR" + (f" · {usd(csa.im)} IM" if csa.im else "")


def csa_editor(csa: CSA, key: str) -> CSA:
    active = st.toggle("Two-way variation margin", value=csa.margined, key=key + "-vm")
    if not active:
        return CSA()
    a, b = st.columns(2)
    freq = a.number_input("Call every (days)", 1, 250, csa.frequency_days, key=key + "-freq")
    mpor = b.number_input(
        "MPOR (days)",
        0,
        250,
        csa.mpor_days,
        key=key + "-mpor",
        help="Business days between default and close-out. The regulatory calculation applies its own floor.",
    )
    a, b = st.columns(2)
    th = a.number_input(
        "Threshold ($k)",
        0.0,
        1e9,
        float(csa.threshold / 1000),
        step=50.0,
        format="%g",
        key=key + "-th",
    )
    mta = b.number_input(
        "MTA ($k)",
        0.0,
        1e9,
        float(csa.mta / 1000),
        step=10.0,
        format="%g",
        key=key + "-mta",
        help="The full transfer settles when its magnitude reaches the minimum transfer amount.",
    )
    im = st.number_input(
        "Segregated IM per side ($k)",
        0.0,
        1e9,
        float(csa.im / 1000),
        step=25.0,
        format="%g",
        key=key + "-im",
    )
    note("Business days, 250 per year. Cash VM earns USD overnight interest. IM stays segregated.")
    return CSA(True, th * 1000, mta * 1000, freq, mpor, im * 1000)


def credit_editor(ws: Workspace, credit: Credit, key: str) -> Credit:
    ref = ws.market.cpty
    a, b = st.columns(2)
    shift = a.number_input(
        "CDS shift (bp)", -10000.0, 10000.0, float(credit.spread_bp), step=1.0, key=key + "-cds"
    )
    recovery = b.number_input(
        "Recovery (%)", 0.0, 99.0, float(credit.recovery * 100), step=1.0, key=key + "-recovery"
    )
    if 5.0 in ref.times:
        five = ref.spreads[ref.times.index(5.0)] * 10000 + shift
        note(f"5Y CDS {five:.1f} bp. The shift applies to the whole strip for this counterparty.")
    else:
        note("The parallel shift applies to every CDS tenor for this counterparty.")
    return Credit(shift, recovery / 100)


def terms_editor(
    ws: Workspace, agreement: Agreement, credit: Credit, key: str
) -> tuple[Agreement, Credit]:
    title("Collateral terms", tag="Set")
    terms = csa_editor(agreement.csa, key)
    title("Credit curve", tag="Name")
    risk = credit_editor(ws, credit, key)
    return replace(agreement, csa=terms), risk


def entity(book: Book, default: Trade, key: str) -> Agreement:
    """Let a ticket introduce a counterparty or set without changing session state."""
    names = list(dict(book.credits))
    if default.counterparty not in names:
        names.append(default.counterparty)
    cp = st.selectbox(
        "Counterparty",
        names,
        index=names.index(default.counterparty),
        accept_new_options=True,
        key=key + "-name",
        help="Enter a new name to create a counterparty.",
    )
    if not cp:
        raise ValueError("Choose a counterparty or enter a new name.")
    labels = [s.name for s in book.agreements if s.counterparty == cp]
    if default.counterparty == cp and default.netting_set not in labels:
        labels.append(default.netting_set)
    chosen = labels.index(default.netting_set) if default.netting_set in labels else 0
    net = st.selectbox(
        "Netting agreement",
        labels,
        index=chosen if labels else None,
        placeholder="Enter a new set ID",
        accept_new_options=True,
        key=key + "-set-" + cp,
        help="Type a new unique agreement ID to keep this trade legally separate.",
    )
    if not net:
        raise ValueError("Enter a netting set ID for this counterparty.")
    existing = next((s for s in book.agreements if s.name == net), None)
    if existing is not None and existing.counterparty != cp:
        raise ValueError("This agreement belongs to another counterparty. Choose a unique set ID.")
    return existing or Agreement(net, cp)


# Bank side by product, with the direction and option type behind each label.
SIDES: dict[str, dict[str, tuple[int, Literal["", "Payer", "Receiver"]]]] = {
    "IRS": {"Pay fixed": (1, ""), "Receive fixed": (-1, "")},
    "SWPT": {
        "Buy payer": (1, "Payer"),
        "Sell payer": (-1, "Payer"),
        "Buy receiver": (1, "Receiver"),
        "Sell receiver": (-1, "Receiver"),
    },
    "FX": {"Buy EUR": (1, ""), "Sell EUR": (-1, "")},
}
NAMES = {"IRS": "Swap", "SWPT": "Swaption", "FX": "FX forward"}


def _years(box: Any, name: str, low: float, value: float, step: float, key: str) -> float:
    return float(box.number_input(name, low, 50.0, float(value), step, format="%g", key=key))


def _interval(box: Any, terms: Trade | None, key: str) -> float:
    interval = float(terms.frequency) if terms else 0.5
    options = sorted({1 / 12, 0.25, 0.5, 1.0, interval})
    return float(
        box.selectbox(
            "Payment interval",
            options,
            index=options.index(interval),
            format_func=lambda x: f"{x * 12:g} months",
            key=key,
        )
    )


def _dates(
    box: Any, product: str, original: Trade, terms: Trade | None, key: str
) -> tuple[float, float, float]:
    """Return maturity, payment interval and start. The box sits beside the notional."""
    if product == "SWPT":
        begin = terms.start if terms else 1.0
        length = round(terms.maturity - terms.start, 10) if terms else 5.0
        expiry = _years(box, "Expiry (years)", 1 / 366, begin, 0.25, key + "-expiry")
        a, b = st.columns(2)
        length = _years(a, "Swap tenor (years)", 1 / 12, length, 1.0, key + "-tenor")
        return round(expiry + length, 10), _interval(b, terms, key + "-period-SWPT"), expiry
    # After a swaption, go back to the last ticket of this kind or keep the swap tenor.
    known = terms if original.product == "SWPT" else original
    years = known.maturity if known else round(original.maturity - original.start, 10)
    term = _years(box, "Maturity (years)", 1 / 366, years, 0.25, key + "-term")
    if product == "FX":
        return term, 0.5, 0.0
    panel = st.expander("Swap schedule")
    period = _interval(panel, terms, key + "-period")
    begin = terms.start if terms else 0.0
    start = _years(panel, "Forward start (years)", 0.0, begin, 0.25, key + "-start")
    with panel:
        note(
            "Both legs use the same interval. Maturity is measured from today. The last period may be a stub."
        )
    return term, period, start


def _premium_note(ws: Workspace, trade: Trade) -> None:
    """Show the premium with the two volatilities a swaption trader compares."""
    model = model_for(ws.market, ws.settings)
    fair = premium(trade, model)
    size = fair * trade.usd_notional(ws.market.spot)
    note(f"Premium  {offer(fair, trade.product)} · {usd(size, full=True)}", "info")
    vol = implied_vol(trade, model)
    parts = [] if isnan(vol) else [f"Normal vol {vol * 1e4:.2f} bp"]
    fit = ws.market.usd_hw if trade.currency == "USD" else ws.market.eur_hw
    for p in fit.points:
        gap = abs(p.expiry - trade.start) + abs(p.tenor - (trade.maturity - trade.start))
        if p.observed is not None and gap < 1e-6:
            parts.append(f"{life(trade)} ATM quote {p.observed * 1e4:.2f} bp")
    if parts:
        note(" · ".join(parts))


def ticket(
    ws: Workspace,
    original: Trade,
    key: str,
    *,
    editable_id: bool = False,
    previous: Book | None = None,
    at_market: bool = False,
    remembered: Mapping[str, Trade] | None = None,
) -> tuple[Trade, Book, bool]:
    """Return a fully validated proposal. Nothing here mutates the current book."""
    book = ws.book
    product = cast(
        Literal["IRS", "FX", "SWPT"],
        st.segmented_control(
            "Product",
            list(NAMES),
            format_func=NAMES.__getitem__,
            default=original.product,
            required=True,
            label_visibility="collapsed",
            width="stretch",
            key=key + "-product",
        ),
    )
    ir = product != "FX"
    # A change of product restores the last ticket of that kind. The EUR notional
    # of a forward must never become the currency of a swap.
    terms = original if product == original.product else (remembered or {}).get(product)
    proposed_id = (
        original.id if editable_id or product == original.product else next_id(book, product)
    )
    if editable_id:
        proposed_id = st.text_input("Trade ID", value=proposed_id, max_chars=32, key=key + "-id")
    target = entity(book, original, key)
    cp = target.counterparty
    if previous:
        target = next(
            (a for a in previous.agreements if a.name == target.name and a.counterparty == cp),
            target,
        )
    credit = dict((previous or book).credits).get(cp, Credit())
    a, b = st.columns([1.37, 1])
    choices = list(SIDES[product])
    side = a.selectbox(
        "Bank side",
        choices,
        index=choices.index(terms.side) if terms else int(original.direction == -1),
        key=key + "-side-" + product,
    )
    direction, option = SIDES[product][side]
    rates = terms or (original if original.product != "FX" else None)
    ccy = cast(
        Literal["USD", "EUR"],
        b.selectbox(
            "Notional CCY",
            ["USD", "EUR"] if ir else ["EUR"],
            index=int(ir and rates is not None and rates.currency == "EUR"),
            disabled=not ir,
            key=key + "-ccy-" + product,
        ),
    )
    a, b = st.columns(2)
    size = a.number_input(
        f"Notional ({ccy} m)",
        1e-8,
        1e6,
        float(original.notional / 1e6),
        step=1.0,
        format="%g",
        key=key + "-size",
    )
    term, period, start = _dates(b, product, original, terms, key)
    trade = Trade(
        proposed_id,
        product,
        cp,
        target.name,
        ccy,
        size * 1e6,
        term,
        0.0 if ir else 1.0,
        direction,
        period,
        start,
        option,
    )
    fair = par_rate(trade, model_for(ws.market, ws.settings))
    lock = st.toggle(
        {"IRS": "Set strike at par", "SWPT": "Strike at the forward", "FX": "Use fair forward"}[
            product
        ],
        value=at_market,
        key=key + "-par-" + product,
    )
    if lock:
        strike = fair
        note(
            {"IRS": "Fixed coupon  ", "SWPT": "ATM strike  ", "FX": "USD per EUR  "}[product]
            + quote(fair, product),
            "info",
        )
    else:
        seed = terms.strike if terms is not None and not at_market else fair
        if not (-0.5 <= seed <= 1.0 if ir else 0.0001 <= seed <= 100.0):
            seed = 0.0 if ir else ws.market.spot
            note(
                "The fair quote exceeds ticket limits. Check curve extrapolation and enter a valid strike.",
                "warn",
            )
        if ir:
            strike = (
                st.number_input(
                    "Fixed coupon (%)" if product == "IRS" else "Strike (%)",
                    -50.0,
                    100.0,
                    float(seed * 100),
                    step=0.01,
                    format="%.4f",
                    key=key + "-fixed",
                )
                / 100
            )
        else:
            strike = st.number_input(
                "Outright (USD per EUR)",
                0.0001,
                100.0,
                float(seed),
                step=0.0001,
                format="%.5f",
                key=key + "-fx",
            )
        note(
            {"IRS": "Par coupon  ", "SWPT": "Forward swap rate  ", "FX": "Fair forward  "}[product]
            + quote(fair, product)
        )
    trade = replace(trade, strike=strike)
    if product == "SWPT":
        _premium_note(ws, trade)
    with st.expander("Collateral and credit"):
        target, credit = terms_editor(ws, target, credit, key + "-terms-" + cp + "-" + target.name)
    note(
        f"{csa_name(target.csa)} · CDS {fmt(credit.spread_bp, '+g')} bp · R {pct(credit.recovery, 0)}"
    )
    return trade, book.with_terms(target, credit), lock
