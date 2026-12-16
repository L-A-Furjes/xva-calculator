"""Five steps through the opening example, shown above the real pages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from html import escape

import streamlit as st

from xva_app.design import quote, usd
from xva_app.state import Workspace, navigate, reopen
from xva_core.deal import Deal
from xva_core.domain import Trade
from xva_core.portfolios import candidate, preset


@dataclass(frozen=True)
class Step:
    page: str
    panel: str
    title: str
    text: Callable[[Deal], str]


def _opposite(d: Deal) -> Trade:
    """The largest swap that offsets the ticket inside its agreement."""
    t = d.trade
    terms = (t.product, t.currency, t.netting_set, -t.direction)
    return max(
        (
            x
            for x in d.before.book.trades
            if (x.product, x.currency, x.netting_set, x.direction) == terms
        ),
        key=lambda x: x.notional,
    )


def _request(d: Deal) -> str:
    t = d.trade
    return (
        f"{t.counterparty} wants to receive a fixed rate on {t.currency} {t.notional / 1e6:g}m for {t.maturity:g} years. "
        f"At {quote(d.fair, t.product)}, today’s market rate, the swap is worth zero before any adjustment. "
        "Should the bank pay that rate?"
    )


def _alone(d: Deal) -> str:
    return (
        "The client may default when it owes the bank, and the swap needs funding and capital. "
        f"Valued without the rest of the book, these adjustments cost {usd(-d.standalone.xva.total, full=True)}. "
        "The Standalone column gives the detail."
    )


def _book(d: Deal) -> str:
    x = _opposite(d)
    return (
        f"In {x.id} the bank receives {quote(x.strike, x.product)} from the same client on {x.currency} {x.notional / 1e6:g}m, "
        f"under the same agreement {x.netting_set}. When rates fall, that swap gains and the new one loses. "
        "If the client defaults, only the net amount is owed."
    )


def _together(d: Deal) -> str:
    return (
        f"The 95% exposure peak goes from {usd(d.before.profile.peak)} to {usd(d.after.profile.peak)} and the regulatory "
        f"exposure from {usd(d.before.ead)} to {usd(d.after.ead)}. Credit, funding and capital costs all fall. "
        f"Adding the swap is worth {usd(d.delta.total, full=True, signed=True)} to the bank."
    )


def _price(d: Deal) -> str:
    alone = -d.standalone.xva.total / d.pv01
    return (
        f"It breaks even at {quote(d.quote, d.trade.product)}, {d.shift:.2f} bp above the market rate. "
        f"Without {_opposite(d).id} it would break even {alone:.2f} bp below. "
        "The same swap has two prices, and the book decides which one applies."
    )


STEPS = (
    Step("Deal pricing", "panel-ticket", "A client asks for a swap", _request),
    Step("Deal pricing", "panel-deal-breakdown", "Alone, the swap costs money", _alone),
    Step("Portfolio", "panel-blotter", "The book already holds the opposite swap", _book),
    Step("Deal pricing", "panel-deal-chart", "Together they carry less risk", _together),
    Step("Deal pricing", "panel-deal-quote", "The bank can pay more than the market", _price),
)


def example(ws: Workspace) -> Deal | None:
    """The opening deal, or None once the session holds another book or ticket."""
    d = ws.deal
    if d is None or ws.restricted or ws.book != preset("Cross-asset", ws.market):
        return None
    if d.before.book != ws.book or d.trade != candidate(ws.book, ws.market, ws.settings):
        return None
    # The story needs these signs. Extreme policy settings can reverse them.
    return d if d.standalone.xva.total < 0 < d.delta.total else None


def _show(index: int) -> None:
    st.session_state["tour"] = index
    navigate(STEPS[index].page)


def start() -> None:
    if example(st.session_state["desk"]) is None:
        reopen()
    _show(0)


def close() -> None:
    st.session_state["tour"] = None


# Scroll the panel below the guide. A wide screen often shows it already.
_REVEAL = """<script>setTimeout(() => {
  const guide = document.querySelector(".st-key-tour");
  const panel = document.querySelector(".st-key-PANEL");
  if (!guide || !panel) return;
  const frame = guide.closest(":has(> .st-key-tour-slot)");
  const top = parseFloat(getComputedStyle(frame).top) + guide.offsetHeight + 16;
  const tall = panel.offsetHeight > innerHeight - top - 16;
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  panel.style.scrollMargin = `${top}px 0 16px`;
  panel.scrollIntoView({
    block: tall || innerWidth < 729 ? "start" : "nearest",
    behavior: calm ? "auto" : "smooth",
  });
}, 350)</script>"""


def _close_button(label: str) -> None:
    # The stylesheet shows the icon alone. Screen readers still get the label.
    st.button(label, key="tour-close", icon=":material/close:", on_click=close)


def invitation(ws: Workspace) -> None:
    """Offer the tour once, with the two numbers it explains."""
    if "tour" in st.session_state or (d := example(ws)) is None:
        return
    with st.container(key="tour-offer", horizontal=True, vertical_alignment="center", gap="small"):
        st.html(
            '<p class="x-tour">The same swap costs this bank '
            f"<b>{usd(-d.standalone.xva.total, full=True)}</b> on its own and adds "
            f"<b>{usd(d.delta.total, full=True)}</b> to its book. See why in {len(STEPS)} steps.</p>"
        )
        st.button(
            "Follow the trade",
            key="tour-start",
            icon=":material/arrow_forward:",
            icon_position="right",
            on_click=start,
        )
        _close_button("Hide the guide")


def guide(ws: Workspace, page: str) -> None:
    """Describe the current step and outline its panel on the page below."""
    index = st.session_state["tour"]
    step = STEPS[index]
    d = example(ws)
    with st.container(key="tour", horizontal=True, vertical_alignment="center", gap="small"):
        if d is None:
            st.html(
                '<div class="x-tour"><b>The example has changed</b>'
                "<p>These steps describe the opening portfolio and ticket. "
                "Restart to restore both, or close the guide to keep your changes.</p></div>"
            )
            st.button("Restart", key="tour-restart", on_click=start)
            _close_button("Close the guide")
            return
        st.html(
            f'<div class="x-tour"><small>{index + 1} / {len(STEPS)}</small><b>{escape(step.title)}</b>'
            f"<p>{escape(step.text(d))}</p></div>"
        )
        if page != step.page:
            st.button(f"Return to {step.page}", key="tour-resume", on_click=_show, args=(index,))
            _close_button("Close the guide")
            return
        if index:
            st.button("Back", key="tour-back", on_click=_show, args=(index - 1,))
        if index + 1 < len(STEPS):
            st.button("Next", key="tour-next", type="primary", on_click=_show, args=(index + 1,))
        else:
            st.button("Try it yourself", key="tour-finish", type="primary", on_click=close)
        _close_button("Close the guide")
    st.html(
        f"<style>.st-key-{step.panel}{{outline:2px solid var(--x-teal);}}</style>"
        + _REVEAL.replace("PANEL", step.panel),
        unsafe_allow_javascript=True,
    )
