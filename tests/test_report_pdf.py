"""Reconcile printed figures to the engine and check report provenance and pagination."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from math import fsum
from pathlib import Path

import numpy as np
import pytest
from pypdf import PdfReader

from xva_core.curves import CUSTOM, SNAPSHOT, Market
from xva_core.curves.market import build_market
from xva_core.deal import Deal, incremental
from xva_core.domain import CSA, Agreement, Book, Credit, Settings, Trade
from xva_core.engine.results import Result
from xva_core.engine.valuation import value
from xva_core.portfolios import candidate, preset
from xva_core.reporting.pdf import pdf_report
from xva_core.risk import Shock, impact, sensitivities, stress_suite


@pytest.fixture(scope="module")
def ticket(base_run: Result) -> Deal:
    b, m, s = base_run.book, base_run.market, base_run.settings
    return incremental(b, candidate(b, m, s), m, s)


def _read(blob: bytes) -> list[str]:
    """Check page bounds while extracting amounts, independent of line breaks."""
    reader = PdfReader(BytesIO(blob))

    def check_position(
        text: str, cm: list[float], tm: list[float], font: object, size: float
    ) -> None:
        if text.strip():
            x, y = tm[4:6]
            assert 37 <= x < 558 and (y == 32 or 66 <= y <= 810), (text, x, y)

    pages = []
    for i, page in enumerate(reader.pages, 1):
        body = page.extract_text(visitor_text=check_position)
        normalized = " ".join(body.replace("−", "-").split())
        assert f"{i:02} / {len(reader.pages):02}" in normalized
        assert "Synthetic Demo" in normalized
        pages.append(normalized)
    return pages


def _change(v: float) -> str:
    return f"{v:+,.2f}" if round(v, 2) else "0.00"


def test_full_report_matches_the_engine(base_run: Result, ticket: Deal) -> None:
    r = base_run
    stress, risk = stress_suite(r), sensitivities(r)
    blob = pdf_report(r, ticket, stress, risk)
    pages = _read(blob)
    assert len(pages) == 10
    executive, book, market, profile, costs, trade, scenarios, bumps, capital, notes = pages
    assert f"ADJUSTED VALUE {r.adjusted:,.2f} CLEAN MTM {r.clean:,.2f}" in executive
    assert f"TOTAL XVA {_change(r.xva.total)}" in executive
    assert f"PEAK PFE 95% {r.profile.peak:,.0f}" in executive
    assert f"AVERAGE EPE {r.profile.average:,.0f}" in executive
    assert f"REGULATORY EAD {r.ead:,.0f}" in executive
    assert f"{r.uncertainty.lower:,.2f} to {r.uncertainty.upper:,.2f}" in executive
    for t in r.book.trades:
        assert t.id in book and f"{t.notional:,.2f}" in book
        assert f"{r.trades[t.id].clean:,.0f}" in book
    assert f"EUR/USD spot {r.market.spot:.5f}" in market
    assert f"{r.market.fx_forward(5):.5f}" in market
    assert f"{r.market.usd.df(5):.5f}" in market
    for q in (r.gross, r.unsecured, r.profile):
        assert f"{q.average:,.0f} {q.peak:,.0f}" in profile
    for key, amount in r.xva.items().items():
        assert f"{key} {_change(amount)}" in costs
    assert _change(r.netting_benefit) in costs and _change(r.collateral_benefit) in costs
    assert f"INCREMENTAL XVA {_change(ticket.delta.total)}" in trade
    assert f"INDICATIVE QUOTE {ticket.quote:.5%}" in trade
    assert f"QUOTE SHIFT {ticket.shift:+.3f} bp" in trade
    assert _change(ticket.benefit) in trade and _change(ticket.netting_benefit) in trade
    assert f"{ticket.uncertainty.lower:,.2f} to {ticket.uncertainty.upper:,.2f}" in trade
    for cases, text in ((stress, scenarios), (risk, bumps)):
        for item in cases:
            assert item.name in text
            assert f"{_change(item.xva.total)} {_change(item.adjusted)}" in text
    assert f"FINAL EAD {r.ead:,.0f}" in capital
    assert f"REGULATORY PFE {fsum(s.capital.pfe for s in r.sets.values()):,.0f}" in capital
    for s in r.sets.values():
        assert f"{s.capital.multiplier:.4f}" in capital
        for leg in s.capital.legs:
            assert leg.trade_id in capital
            assert f"{leg.maturity_factor:.4f} {leg.effective_notional:,.0f}" in capital
    assert f"{r.settings.paths:,} paths" in notes and f"Seed {r.settings.seed}" in notes
    assert r.market.as_of in notes and all(r.run_id in page for page in pages)
    assert "gross supervisory add-ons" in notes
    assert f"Stress cases {len(stress)}" in notes and f"Sensitivity bumps {len(risk)}" in notes

    reader = PdfReader(BytesIO(blob))
    assert len(reader.outline) == len(pages)
    assert reader.metadata and reader.metadata.title == "xVA | Counterparty risk report"
    annotations = reader.pages[-1].annotations
    assert annotations is not None and len(annotations) == 3
    for page in reader.pages:
        assert page.mediabox.width == pytest.approx(595.28, abs=0.01)
        assert page.mediabox.height == pytest.approx(841.89, abs=0.01)
        assert not page.images  # charts and the logo are vector paths


def test_only_completed_analyses_are_printed(base_run: Result) -> None:
    cases = (impact(base_run, Shock("No change", "0 bp")),)
    pages = _read(pdf_report(base_run, stresses=cases))
    assert len(pages) == 8
    assert "No change 0 bp" in pages[5]
    assert "Pre-trade omitted / Stress cases 1 / Sensitivity bumps 0" in pages[-1]
    assert all("Incremental pricing" not in p and "Sensitivities" not in p for p in pages)


def test_missing_quotes_and_long_shock_labels(demo_market: Market, fast: Settings) -> None:
    quotes = tuple(
        replace(q, value=None) if q.family in ("FX_VOL", "FX_FORWARD") else q
        for q in demo_market.quotes
    )
    market = build_market(quotes, demo_market.as_of, demo_market.source)
    r = value(preset("Rates", market), market, replace(fast, a_usd=0.25))
    name = "Liquidity stress " + "above normal funding conditions " * 3 + "on EUR"
    case = impact(r, Shock(name, "Funding +10 bp", funding_bp=10))
    pages = _read(pdf_report(r, stresses=(case,)))
    assert f"{market.available} of {len(quotes)} observations available" in pages[2]
    assert "model assumption" in pages[2] and "Override · reversion" in pages[2]
    assert "largest difference" not in pages[2]
    assert "…" in pages[5] and name in pages[5]


def test_forward_start_and_binding_cap(demo_market: Market, fast: Settings) -> None:
    owner = Agreement("New set", "Corporate", CSA(margined=True, threshold=100e6))
    trade = Trade("Payer", "IRS", "Corporate", owner.name, "USD", 1e6, 3, 0.02, 1, start=1)
    book = Book("Single swap", (trade,), (owner,), (("Corporate", Credit()),))
    r = value(book, demo_market, fast)
    c = r.sets[owner.name].capital
    assert c.capped
    pages = _read(pdf_report(r))
    assert "6M from 1Y" in pages[1]
    assert f"CAP REDUCTION {c.uncapped_ead - c.ead:,.0f}" in pages[5]
    assert f"{c.ead:,.0f}*" in pages[5] and "Asterisks mark binding caps" in pages[5]


def test_fx_ticket_has_its_own_grid_and_terms(base_run: Result) -> None:
    b, m, s = base_run.book, base_run.market, base_run.settings
    agreement = replace(b.agreements[0], csa=CSA(True, 12_345, 1_000, 3, 5, 23_456))
    revised = b.with_terms(agreement, Credit(37.25, 0.39))
    t = Trade("SELL", "FX", agreement.counterparty, agreement.name, "EUR", 1.4e6, 2.123, 1.18, -1)
    deal = incremental(revised, t, m, s)
    assert deal.before.run_id != base_run.run_id
    page = _read(pdf_report(base_run, deal))[5]
    assert f"INDICATIVE QUOTE {deal.quote:.6f}" in page
    assert f"QUOTE SHIFT {deal.shift:+.3f} pips" in page
    assert "CDS shift +37.25 bp" in page and "IM 23,456" in page
    assert deal.before.run_id in page and "revised terms" in page


def test_swaption_book_and_premium_ticket(demo_market: Market, fast: Settings) -> None:
    r = value(preset("Rate options", demo_market), demo_market, fast)
    option = replace(r.book.trades[0], id="SWPT-NEW", direction=1)
    deal = incremental(r.book, option, demo_market, fast)
    pages = _read(pdf_report(r, deal))
    body = " ".join(pages)
    register = next(page for page in pages if "Trade register" in page)
    for shown in ("SWAPTIONS", "SWPT · Sell payer", "USD · 1Y × 5Y"):
        assert shown in register
    ticket = next(page for page in pages if "Incremental pricing" in page)
    assert "FAIR PREMIUM" in ticket and "USD / NOTIONAL BP" in ticket and "4,000.00" in ticket
    assert f"{deal.quote * 1e4:,.2f} bp" in ticket and "The bank pays at most" in ticket
    for leg in r.sets["AST-01"].capital.legs:
        assert f"{leg.delta:+.4g}" in body


@pytest.mark.parametrize("source", [SNAPSHOT, CUSTOM, "Unknown"])
def test_no_private_market_or_derivative_is_rendered(
    base_run: Result, ticket: Deal, source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_draw(_: Result) -> None:
        pytest.fail("A private input reached the renderer")

    monkeypatch.setattr("xva_core.reporting.pdf.Paper", unexpected_draw)
    private = replace(base_run, market=replace(base_run.market, source=source))
    with pytest.raises(ValueError, match="Synthetic Demo"):
        pdf_report(private)
    for modified in (
        replace(ticket, before=private),
        replace(ticket, after=private),
        replace(ticket, standalone=private),
    ):
        with pytest.raises(ValueError, match="Synthetic Demo"):
            pdf_report(base_run, modified)
    leaked = replace(impact(base_run, Shock("Private", "0 bp")), private=True)
    with pytest.raises(ValueError, match="Synthetic Demo"):
        pdf_report(base_run, stresses=(leaked,))
    with pytest.raises(ValueError, match="Synthetic Demo"):
        pdf_report(base_run, sensitivities=(leaked,))


def test_stale_risk_with_common_random_numbers_is_rejected(base_run: Result) -> None:
    change = impact(base_run, Shock("Funding", "+2 bp", funding_bp=2))
    new = value(base_run.book, base_run.market, replace(base_run.settings, hurdle=0.15))
    assert new.run_id == base_run.run_id and new.valuation_id != base_run.valuation_id
    with pytest.raises(ValueError, match="Run risk"):
        pdf_report(new, stresses=(change,))
    with pytest.raises(ValueError, match="Run risk"):
        pdf_report(base_run, sensitivities=(replace(change, run_id="different grid"),))


def test_stale_ticket_is_rejected(base_run: Result, ticket: Deal) -> None:
    altered = replace(ticket.before, settings=replace(ticket.before.settings, funding=0.02))
    for case in (
        replace(ticket, before=ticket.after),
        replace(ticket, after=ticket.before),
        replace(ticket, standalone=ticket.after),
        replace(ticket, before=altered),
        replace(ticket, trade=replace(ticket.trade, strike=0.0123)),
    ):
        with pytest.raises(ValueError, match="Reprice"):
            pdf_report(base_run, case)


def test_zero_and_short_portfolios(demo_market: Market, fast: Settings) -> None:
    zero = preset("Offset & netting", demo_market)
    r = value(zero, demo_market, fast)
    pages = _read(pdf_report(r))
    assert len(pages) == 7
    assert "Flat at zero" in pages[0] and "Gross PFE 95%" in pages[0]
    assert "No CVA cost" in pages[0] and "FINAL EAD 0" in pages[5]
    short = replace(zero, trades=(replace(zero.trades[0], maturity=1 / 250),))
    s = replace(fast, fx_vol=0.0, sigma_usd=0.0)
    pages = _read(pdf_report(value(short, demo_market, s)))
    assert "1 trade / 1 counterparty / 1 netting set" in pages[0]
    assert "Override" in pages[2] and "FX spot volatility 0.000%" in pages[2]
    assert "All displayed measures are zero." in pages[3]


def test_long_names_and_notional_extremes_paginate(demo_market: Market, fast: Settings) -> None:
    agreement = Agreement("W" * 32, "Long-dated International Advisory Group")
    t = Trade("FX", "FX", agreement.counterparty, agreement.name, "EUR", 1e12, 0.4, 1.05, 1)
    trades = tuple(replace(t, id=f"TX{i:03d}" + "M" * 27) for i in range(31))
    book = Book("Book A", trades, (agreement,), ((agreement.counterparty, Credit()),))
    pages = _read(pdf_report(value(book, demo_market, fast)))
    assert len(pages) > 10
    register = [p for p in pages if "Trade register" in p]
    capital = [p for p in pages if "Supervisory inputs by trade" in p]
    assert len(register) > 1 and len(capital) > 1
    for section in (register, capital):
        for i in range(len(trades)):
            assert " ".join(section).count(f"TX{i:03d}") == 1
        assert all("CONTINUED" in page for page in section[1:])
    assert "tn" in pages[0]


def test_reports_are_isolated_and_in_memory(
    base_run: Result, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    cases = [
        replace(base_run, book=replace(base_run.book, name=f"Portfolio {i}")) for i in range(4)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(pdf_report, cases))
    assert not list(tmp_path.iterdir())
    for i, blob in enumerate(reports):
        assert f"Portfolio {i}" in PdfReader(BytesIO(blob)).pages[0].extract_text()


def test_non_finite_results_cannot_look_like_valid_prices(base_run: Result) -> None:
    with pytest.raises(ValueError, match="finite"):
        pdf_report(replace(base_run, xva=replace(base_run.xva, cva=float("nan"))))
    profile = replace(base_run.profile, epe=np.full_like(base_run.profile.epe, np.nan))
    with pytest.raises(ValueError, match="finite"):
        pdf_report(replace(base_run, profile=profile))
