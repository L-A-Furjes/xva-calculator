"""The guided example must describe the figures on screen and never replace edits silently."""

from dataclasses import replace

import pytest
from streamlit.testing.v1 import AppTest

from tests.test_streamlit_app import launch, success, text, view
from xva_app.design import quote, usd
from xva_app.state import Workspace
from xva_app.tour import STEPS, example
from xva_core.curves import SNAPSHOT
from xva_core.deal import incremental
from xva_core.domain import CSA, Settings
from xva_core.engine.results import Adjustments
from xva_core.portfolios import candidate, preset


def press(a: AppTest, key: str) -> None:
    a.button(key=key).click().run()
    success(a)


def keys(a: AppTest) -> set[str]:
    return {b.key for b in a.button if b.key and b.key.startswith("tour-")}


def test_five_steps_follow_the_figures_of_the_opening_trade() -> None:
    a = launch()
    d = a.session_state["desk"].deal
    alone, joint = -d.standalone.xva.total, d.delta.total
    assert f"<b>{usd(alone, full=True)}</b> on its own" in text(a)
    assert f"<b>{usd(joint, full=True)}</b> to its book" in text(a)
    press(a, "tour-start")
    shown = [
        ["USD 50m for 5 years", quote(d.fair, "IRS")],
        [f"these adjustments cost {usd(alone, full=True)}"],
        ["In IRS-001 the bank receives 3.8804%", "USD 82m", "agreement AST-01"],
        [
            f"from {usd(d.before.profile.peak)} to {usd(d.after.profile.peak)}",
            f"from {usd(d.before.ead)} to {usd(d.after.ead)}",
            f"worth {usd(joint, full=True, signed=True)}",
        ],
        [quote(d.quote, "IRS"), f"{d.shift:.2f} bp above", f"{alone / d.pv01:.2f} bp below"],
    ]
    for i, (step, expected) in enumerate(zip(STEPS, shown, strict=True), 1):
        assert a.session_state["view"] == step.page
        page = text(a)
        assert f"<small>{i} / 5</small><b>{step.title}</b>" in page
        assert f".st-key-{step.panel}{{outline" in page
        for words in expected:
            assert words in page
        assert a.session_state["desk"].deal.delta == d.delta
        if i < len(STEPS):
            press(a, "tour-next")
    press(a, "tour-back")
    assert "<small>4 / 5</small>" in text(a)
    press(a, "tour-next")
    press(a, "tour-finish")
    assert not keys(a) and a.session_state["view"] == "Deal pricing"
    # The offer does not come back by itself. Methods can restart the guide.
    view(a, "Overview")
    assert not keys(a)
    view(a, "Methods")
    press(a, "tour-restart-methods")
    assert "<small>1 / 5</small>" in text(a)


def test_an_edited_ticket_stops_the_story_until_restart() -> None:
    a = launch()
    press(a, "tour-start")
    a.number_input(key="ticket-0-0-size").set_value(75.0).run()
    success(a)
    assert a.session_state["desk"].deal.trade.notional == 75e6
    assert "The example has changed" in text(a) and "tour-next" not in keys(a)
    press(a, "tour-restart")
    assert a.session_state["desk"].deal.trade.notional == 50e6
    assert "A client asks for a swap" in text(a)
    # Another page keeps the step and offers the way back.
    view(a, "Exposure")
    assert keys(a) == {"tour-resume", "tour-close"}
    assert ".st-key-panel-ticket{outline" not in text(a)
    press(a, "tour-resume")
    assert a.session_state["view"] == "Deal pricing"
    press(a, "tour-close")
    assert not keys(a)


def test_the_offer_can_be_hidden() -> None:
    a = launch()
    assert keys(a) == {"tour-start", "tour-close"}
    press(a, "tour-close")
    assert not keys(a)


@pytest.mark.parametrize("case", ["book", "terms", "private", "sign", "unpriced"])
def test_the_story_is_only_told_about_the_opening_example(case, demo_market, fast) -> None:
    book = preset("Rate options" if case == "book" else "Cross-asset", demo_market)
    d = incremental(book, candidate(book, demo_market, fast), demo_market, fast)
    ws = Workspace(book, demo_market, fast, d.before, 0.0, d)
    assert (example(ws) is d) is (case != "book")
    if case == "terms":
        agreement = replace(book.agreements[0], csa=CSA(margined=True))
        revised = book.with_terms(agreement, dict(book.credits)[agreement.counterparty])
        ws.deal = incremental(revised, d.trade, demo_market, fast)
    elif case == "private":
        ws.market = replace(demo_market, source=SNAPSHOT)
    elif case == "sign":
        free = Adjustments(0, 0, 0, 0, 0)
        ws.deal = replace(d, standalone=replace(d.standalone, xva=free))
    elif case == "unpriced":
        ws.deal = None
    assert example(ws) is None


def test_the_example_survives_a_change_of_sampling(demo_market) -> None:
    book, settings = preset("Cross-asset", demo_market), Settings(paths=512, seed=7)
    d = incremental(book, candidate(book, demo_market, settings), demo_market, settings)
    assert example(Workspace(book, demo_market, settings, d.before, 0.0, d)) is d
