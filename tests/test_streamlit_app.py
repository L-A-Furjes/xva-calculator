"""Exercise the actual Streamlit script, callbacks and in-session valuation state."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from shutil import copytree, ignore_patterns
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from xva_app import state
from xva_app.design import amount_change, horizon, usd
from xva_app.scenarios import scenarios
from xva_app.state import Workspace, local_enabled
from xva_app.views.market_io import snapshot_bytes
from xva_core.curves import CreditQuotes, custom_template, load_custom
from xva_core.domain import Settings
from xva_core.engine.valuation import value
from xva_core.risk import GREEKS, STRESSES

APP = Path(__file__).resolve().parents[1] / "xva_app" / "app.py"


def test_entry_point_uses_the_deployed_sources_across_reruns(tmp_path: Path) -> None:
    """Start outside the checkout with an isolated interpreter, as for the console launcher."""
    check = """
import runpy
import sys
from pathlib import Path

script = Path(sys.argv[1])
root = script.parents[1]
for _ in range(2):
    runpy.run_path(str(script))
    for name in ("xva_app", "xva_core"):
        assert Path(sys.modules[name].__file__).resolve().parent == root / name
    assert sys.path.count(str(root)) == 1
"""
    subprocess.run([sys.executable, "-I", "-c", check, str(APP)], check=True, cwd=tmp_path)


def test_update_under_a_running_process_reaches_every_session(tmp_path: Path) -> None:
    """Replace the files between two runs, as a hosted deployment does."""
    for name in ("xva_app", "xva_core"):
        copytree(APP.parents[1] / name, tmp_path / name, ignore=ignore_patterns("__pycache__"))
    check = """
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

root = Path(sys.argv[1])

def edit(name, old, new):
    source = (root / name).read_text(encoding="utf-8")
    assert source.count(old) == 1
    (root / name).write_text(source.replace(old, new), encoding="utf-8")

def start():
    return AppTest.from_file(str(root / "xva_app" / "app.py"), default_timeout=60).run()

def notional(session):
    assert not session.exception, [e.message for e in session.exception]
    return session.session_state["desk"].deal.trade.notional

opened = start()
assert notional(opened) == 50e6
edit("xva_core/portfolios.py", '"USD", 50e6, 5.0', '"USD", 40e6, 5.0')
edit("xva_app/state.py", "def navigate(", "def added() -> None: ...\\n\\n\\ndef navigate(")
edit("xva_app/tour.py", "import Workspace, navigate", "import Workspace, added, navigate")
assert notional(start()) == 40e6
assert notional(opened.run()) == 40e6
assert "app was updated" in opened.toast[0].value
assert notional(opened.run()) == 40e6 and not opened.toast
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", check, str(tmp_path)], check=True)


def launch() -> AppTest:
    result = AppTest.from_file(str(APP), default_timeout=45).run()
    success(result)
    return result


def success(a: AppTest) -> None:
    assert not list(a.exception), [e.message for e in a.exception]
    assert not list(a.error), [e.value for e in a.error]
    assert not list(a.warning), [e.value for e in a.warning]


def text(a: AppTest) -> str:
    return " ".join(element.proto.body for element in a.get("html"))


def view(a: AppTest, page: str) -> None:
    a.pills(key="view").set_value(page).run()
    success(a)


def test_opening_is_self_contained_and_presentational_changes_are_free(monkeypatch) -> None:
    monkeypatch.delenv("XVA_SNAPSHOT_PATH", raising=False)
    monkeypatch.delenv("XVA_LOCAL_MARKET", raising=False)
    a = launch()
    ws = a.session_state["desk"]
    assert ws.market.source == "Synthetic Demo" and not ws.restricted
    assert len(a.get("plotly_chart")) == 2 and len(ws.result.trades) == 9
    assert ws.result.run_id == ws.deal.before.run_id
    with patch(
        "xva_core.engine.valuation.simulate",
        side_effect=AssertionError("Displayed data must be reused"),
    ):
        for mode in ("No CSA", "Compare", "Current CSA"):
            a.segmented_control(key="filter-exposure").set_value(mode).run()
            success(a)
        for page in (
            "Portfolio",
            "Exposure",
            "xVA",
            "SA-CCR",
            "Market data",
            "Methods",
            "Overview",
        ):
            view(a, page)
        a.button(key="open-deal").click().run()
        success(a)
        assert a.pills(key="view").value == "Deal pricing"
        a.segmented_control(key="filter-deal").set_value("ENE").run()
        success(a)
    assert a.session_state["desk"].result is ws.result


def test_all_secondary_views_use_real_outputs() -> None:
    a = launch()
    seen = set()
    for page in state.VIEWS:
        if page in ("Overview", "Deal pricing", "Risk & stress"):
            continue
        view(a, page)
        sections = a.pills[-1]
        assert sections.key != "view"
        for label in sections.options:
            seen.add(label)
            a.pills(key=sections.key).set_value(label).run()
            success(a)
    assert {
        "Set details",
        "Balances",
        "Data & import",
        "Market model",
        "Convergence",
        "Breakdown",
    } <= seen


def test_wrong_way_stress_and_credit_ladders_open_with_results() -> None:
    a = launch()
    ws = a.session_state["desk"]
    view(a, "xVA")
    a.pills(key="section-costs").set_value("Wrong-way risk").run()
    success(a)
    first = ws.wwr
    assert first.beta == 0.6 and first.stressed < first.base
    a.number_input(key="wwr-beta").set_value(0.0).run()
    success(a)
    assert ws.wwr.stressed == pytest.approx(ws.wwr.base)
    view(a, "Risk & stress")
    a.pills(key="section-risks").set_value("Buckets").run()
    success(a)
    assert list(ws.buckets) == ["Client CDS"] and len(ws.buckets["Client CDS"]) == 8
    # A curve ladder reprices every path, so it waits for the button.
    a.segmented_control(key="filter-strip").set_value("USD OIS").run()
    success(a)
    assert "USD OIS" not in ws.buckets
    assert "Calculate USD OIS" in [b.label for b in a.button]


def test_price_edit_rerun_and_book() -> None:
    a = launch()
    view(a, "Deal pricing")
    a.number_input(key="ticket-0-0-size").set_value(34.5).run()
    success(a)
    proposal = a.session_state["desk"].deal
    assert proposal.trade.notional == 34_500_000
    with patch(
        "xva_app.state.value", side_effect=AssertionError("Unnecessary second base valuation")
    ):
        a.button(key="run").click().run()
        success(a)
    repeated = a.session_state["desk"]
    assert repeated.deal.trade == proposal.trade
    assert repeated.deal.delta == proposal.delta
    assert repeated.result.valuation_id == proposal.before.valuation_id
    assert repeated.solution is None
    a.button(key="book-ticket").click().run()
    success(a)
    new = a.session_state["desk"]
    assert new.book.trades[-1] == proposal.trade and len(new.book.trades) == 10
    assert new.deal.trade.id != proposal.trade.id
    assert len(launch().session_state["desk"].book.trades) == 9


def test_switching_product_keeps_each_ticket_in_its_own_currency() -> None:
    a = launch()
    view(a, "Deal pricing")
    product = "ticket-0-0-product"
    first = a.session_state["desk"].deal
    assert first.trade.currency == "USD"
    a.segmented_control(key=product).set_value("FX").run()
    success(a)
    assert a.session_state["desk"].deal.trade.currency == "EUR"
    a.segmented_control(key=product).set_value("IRS").run()
    success(a)
    again = a.session_state["desk"].deal
    assert again.trade == first.trade and again.delta == first.delta

    # A deliberate choice of EUR comes back as well, with its side and schedule.
    a.selectbox(key="ticket-0-0-ccy-IRS").set_value("EUR").run()
    a.selectbox(key="ticket-0-0-side-IRS").set_value("Receive fixed").run()
    a.selectbox(key="ticket-0-0-period").set_value(1.0).run()
    euro = a.session_state["desk"].deal.trade
    assert (euro.currency, euro.direction, euro.frequency) == ("EUR", -1, 1.0)
    for choice in ("FX", "IRS"):
        a.segmented_control(key=product).set_value(choice).run()
        success(a)
    assert a.session_state["desk"].deal.trade == euro


def test_swaption_ticket_quotes_a_premium_and_books() -> None:
    a = launch()
    view(a, "Deal pricing")
    product = "ticket-0-0-product"
    swap = a.session_state["desk"].deal.trade
    a.segmented_control(key=product).set_value("SWPT").run()
    success(a)
    d = a.session_state["desk"].deal
    assert (d.trade.side, d.trade.currency) == ("Buy payer", "USD")
    assert (d.trade.start, d.trade.maturity, d.trade.notional) == (1, 6, swap.notional)
    page = text(a)
    for shown in (
        f"{d.fair * 1e4:,.2f} bp",
        f"{d.quote * 1e4:,.2f} bp",
        "ATM quote",
        "pays at most",
    ):
        assert shown in page
    assert "root-find" not in [b.key for b in a.button]
    a.selectbox(key="ticket-0-0-side-SWPT").set_value("Sell receiver").run()
    a.number_input(key="ticket-0-0-expiry").set_value(0.5).run()
    a.number_input(key="ticket-0-0-tenor").set_value(10.0).run()
    success(a)
    t = a.session_state["desk"].deal.trade
    assert (t.direction, t.option, t.start, t.maturity) == (-1, "Receiver", 0.5, 10.5)
    assert "asks at least" in text(a)
    # The swap comes back with its own maturity, then the option with its own side.
    a.segmented_control(key=product).set_value("IRS").run()
    success(a)
    assert a.session_state["desk"].deal.trade == swap
    a.segmented_control(key=product).set_value("SWPT").run()
    success(a)
    assert a.session_state["desk"].deal.trade == t
    a.button(key="book-ticket").click().run()
    success(a)
    assert a.session_state["desk"].book.trades[-1] == t
    view(a, "Portfolio")
    a.segmented_control(key="filter-product").set_value("SWPT").run()
    success(a)
    assert "6M × 10Y" in text(a)
    view(a, "SA-CCR")
    a.pills(key="section-capital").set_value("Set details").run()
    success(a)


def test_invalid_ticket_cannot_replace_the_book() -> None:
    a = launch()
    view(a, "Deal pricing")
    a.number_input(key="ticket-0-0-start").set_value(6.0).run()
    success(a)
    assert a.session_state["desk"].ticket_error
    assert "book-ticket" not in [b.key for b in a.button]
    a.number_input(key="ticket-0-0-start").set_value(1.0).run()
    success(a)
    assert a.session_state["desk"].deal.trade.start == 1
    assert not a.session_state["desk"].ticket_error


def test_csa_proposal_needs_explicit_application() -> None:
    a = launch()
    view(a, "Exposure")
    a.pills(key="section-exposure").set_value("Compare CSAs").run()
    a.button(key="trial-run").click().run()
    success(a)
    ws = a.session_state["desk"]
    before, proposed = ws.comparison
    assert ws.book == before.book and proposed.book != ws.book
    assert before.run_id == proposed.run_id
    assert proposed.profile.peak < before.profile.peak
    apply = next(b for b in a.button if b.label == "Apply proposal to book")
    apply.click().run()
    success(a)
    assert a.session_state["desk"].book == proposed.book
    assert not a.session_state["desk"].comparison


def test_cached_scenarios_and_restrictions(cross, demo_market, fast) -> None:
    low = replace(demo_market, cpty=CreditQuotes((1.0, 5.0, 10.0), (0.001, 0.0012, 0.0014)))
    r = value(cross, low, fast)
    ws = Workspace(cross, low, fast, r, 0.12)
    suite = scenarios(ws, "Stresses")
    assert len(suite) == len(STRESSES) - 1
    assert len(ws.failures["Stresses"]) == 1
    assert "tightening" in ws.failures["Stresses"][0]
    with patch("xva_app.scenarios.impact", side_effect=AssertionError("Risk cached")):
        assert scenarios(ws, "Stresses") == suite
    assert len(scenarios(ws, "Sensitivities")) == len(GREEKS)
    assert len(scenarios(ws, "USD OIS")) == len(low.usd.times)
    assert len(scenarios(ws, "Client CDS")) == 3


@pytest.mark.parametrize(
    "address,opt_in,expected",
    [
        (None, False, False),
        ("0.0.0.0", True, False),
        ("127.0.0.1", False, False),
        ("127.0.0.1", True, True),
    ],
)
def test_upload_controls_require_a_trusted_local_process(
    monkeypatch, address, opt_in, expected
) -> None:
    monkeypatch.delenv("XVA_SNAPSHOT_PATH", raising=False)
    monkeypatch.setenv("XVA_LOCAL_MARKET", "1" if opt_in else "0")
    get_option = state.st.get_option
    with patch(
        "xva_app.state.st.get_option",
        side_effect=lambda key: address if key == "server.address" else get_option(key),
    ):
        assert local_enabled() is expected
        a = launch()
        view(a, "Portfolio")
        assert any(b.key == "import-positions" for b in a.button) is expected
        view(a, "Market data")
        for tab in ("Model", "Data & import"):
            a.pills(key="section-market").set_value(tab).run()
            success(a)
            if tab == "Model":
                assert any(c.key == "filter-history" for c in a.segmented_control) is expected
            else:
                assert (
                    any((c.key or "").startswith("load-market-") for c in a.selectbox) is expected
                )
            if not expected:
                assert not a.get("file_uploader")
                assert a.session_state["desk"].market.source == "Synthetic Demo"


def test_private_source_and_session_export_lock(monkeypatch, tmp_path) -> None:
    path = tmp_path / "local.xlsx"
    path.write_bytes(b"synthetic test marker")
    monkeypatch.setenv("XVA_SNAPSHOT_PATH", str(path))
    with patch("xva_app.views.market_io.st.get_option", return_value="0.0.0.0"):
        assert not local_enabled()
        with pytest.raises(ValueError, match="configured"):
            snapshot_bytes()
    with patch("xva_app.views.market_io.st.get_option", return_value="127.0.0.1"):
        assert local_enabled() and snapshot_bytes() == path.read_bytes()
        monkeypatch.setenv("XVA_SNAPSHOT_PATH", str(tmp_path / "missing.xlsx"))
        with pytest.raises(ValueError, match="readable"):
            snapshot_bytes()
    a = launch()
    ws = a.session_state["desk"]
    m = load_custom(custom_template())
    ws.market = m
    assert ws.restricted
    a.button(key="export").click().run()
    success(a)
    assert "make-package" not in [b.key for b in a.button]
    assert not a.get("download_button")


def test_failed_settings_are_atomic(base_run) -> None:
    ws = Workspace(base_run.book, base_run.market, base_run.settings, base_run, 0.1)
    session = {"desk": ws, "package": b"valid earlier result"}
    with patch.object(state.st, "session_state", session):
        with pytest.raises(ValueError, match="positive semidefinite"):
            state.commit(ws, settings=Settings(paths=64, rho_de=1, rho_dx=-1, rho_ex=1))
        assert session["desk"] is ws and session["package"]
        new = state.commit(ws, settings=replace(ws.settings, seed=22))
        assert session["desk"] is new and "package" not in session
        assert new.result.run_id != ws.result.run_id
        assert not new.sensitivities and not new.stresses


@pytest.mark.parametrize("value,expected", [(0, "$0"), (-5000, "−$5.00k"), (3400000, "+$3.40M")])
def test_money_signs(value, expected) -> None:
    assert usd(value, signed=True) == expected


def test_risk_colours_follow_the_effect_on_the_bank() -> None:
    assert 'class="positive"' in amount_change(1200) and "+$1,200" in amount_change(1200)
    assert 'class="negative"' in amount_change(1200, risk=True)
    assert "−$1,200" in amount_change(-1200, risk=True)
    assert 'class="positive"' in amount_change(-1200, risk=True)
    assert 'class=""' in amount_change(0, risk=True)


@pytest.mark.parametrize(
    "years,expected",
    [(0, "today"), (0.5, "6M"), (2, "2Y"), (1.496, "1Y 6M − 1d"), (1.5, "1Y 6M"), (1.23, "1.23Y")],
)
def test_dates_read_as_tenors(years, expected) -> None:
    assert horizon(years) == expected


def test_flat_fx_override_is_visible_and_reversible() -> None:
    a = launch()
    view(a, "Market data")
    a.pills(key="section-market").set_value("FX").run()
    success(a)
    assert "10 ATM quotes" in text(a) and "reprices every quote" in text(a)
    before = a.session_state["desk"].result
    a.pills(key="section-market").set_value("Model").run()
    flat = next(x for x in a.number_input if x.label.startswith("Flat FX"))
    assert flat.value is None
    flat.set_value(12.5)
    next(b for b in a.button if b.label == "Apply manual parameters").click().run()
    success(a)
    after = a.session_state["desk"].result
    assert after.run_id == before.run_id
    assert after.settings.fx_vol == 0.125 and after.xva.cva != before.xva.cva
    a.pills(key="section-market").set_value("FX").run()
    assert "flat manual volatility" in text(a)
    a.pills(key="section-market").set_value("Model").run()
    next(b for b in a.button if b.label == "Restore market parameters").click().run()
    success(a)
    assert a.session_state["desk"].result.valuation_id == before.valuation_id


def test_trade_level_tail_analysis_cached_on_request() -> None:
    a = launch()
    view(a, "Exposure")
    a.pills(key="section-exposure").set_value("By entity").run()
    a.segmented_control(key="filter-drill").set_value("Trade").run()
    success(a)
    assert not a.session_state["desk"].contributions
    a.button(key="trade-contribution").click().run()
    success(a)
    assert len(a.session_state["desk"].contributions) == 1
    with patch("xva_core.engine.valuation.simulate", side_effect=AssertionError("Reuse results")):
        a.run()
        success(a)


def test_custom_coupon_stays_unlocked_after_navigation_and_term_change() -> None:
    a = launch()
    view(a, "Deal pricing")
    a.toggle(key="ticket-0-0-par-IRS").set_value(False).run()
    success(a)
    before = a.session_state["desk"].deal.trade
    view(a, "Overview")
    view(a, "Deal pricing")
    assert not a.toggle(key="ticket-0-0-par-IRS").value
    a.number_input(key="ticket-0-0-term").set_value(7.0).run()
    success(a)
    d = a.session_state["desk"].deal
    assert d.trade.strike == pytest.approx(before.strike, abs=1e-14)
    assert d.trade.strike != d.fair


def test_invalid_proposal_survives_run_and_navigation() -> None:
    a = launch()
    view(a, "Deal pricing")
    a.number_input(key="ticket-0-0-start").set_value(6.0).run()
    success(a)
    a.button(key="run").click().run()
    success(a)
    assert a.session_state["desk"].ticket_error
    view(a, "Overview")
    view(a, "Methods")
    view(a, "Deal pricing")
    assert a.session_state["desk"].ticket_error
    assert a.number_input(key="ticket-0-0-start").value == 6.0
    assert "book-ticket" not in [b.key for b in a.button]
    a.number_input(key="ticket-0-0-start").set_value(0.0).run()
    success(a)
    assert not a.session_state["desk"].ticket_error


def test_out_of_range_custom_par_coupon_keeps_editing_available() -> None:
    a = launch()
    ws = a.session_state["desk"]
    m = load_custom(b"""as_of,family,tenor,swap,value,unit,source
2026-09-30,OIS_USD,1D,,0.04,rate,Example
2026-09-30,OIS_USD,2D,,0.45,rate,Example
2026-09-30,OIS_EUR,1Y,,0.02,rate,Example
2026-09-30,FX_SPOT,SPOT,,1.12,USD/EUR,Example
2026-09-30,CDS_CP,5Y,,0.01,spread,Example
2026-09-30,CDS_BANK,5Y,,0.01,spread,Example
""")
    with patch.object(state.st, "session_state", {"view": "Market data"}):
        private = state.commit(ws, market=m, settings=replace(ws.settings, paths=128))
    a.session_state["desk"] = private
    view(a, "Overview")
    view(a, "Deal pricing")
    assert a.session_state["desk"].ticket_error
    assert "book-ticket" not in [b.key for b in a.button]
    view(a, "Portfolio")
    a.button(key="new-trade").click().run()
    success(a)
