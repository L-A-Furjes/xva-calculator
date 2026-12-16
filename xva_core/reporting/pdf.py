"""Generate the synthetic-market risk report from completed valuation results."""

from __future__ import annotations

from collections.abc import Sequence
from math import fsum
from threading import Lock

import numpy as np

from xva_core import __version__
from xva_core.deal import Deal
from xva_core.domain import PRODUCTS
from xva_core.engine.credit import model_for
from xva_core.engine.results import Result
from xva_core.risk import Impact

from .pdf_analysis import adjustments, capital, deal_page, exposure, risk_page
from .pdf_charts import Trace, line_chart
from .pdf_style import (
    BLUE,
    BODY_TEXT,
    HEIGHT,
    INK,
    LEFT,
    RUST,
    TEAL,
    Cell,
    Metric,
    Paper,
    life,
    measure,
    number,
    pct,
    short_label,
    term,
    tone,
)
from .validation import validate_report

# ReportLab shares dynamic TrueType font state across documents.
_RENDER_LOCK = Lock()


def _summary(p: Paper) -> None:
    r = p.r
    b = r.book
    names, sets = len(r.names), len(r.sets)
    p.page(
        "Portfolio review",
        "Executive summary",
        f"{short_label(b.name, 450, 9)}    /    {len(b.trades)} {'trade' if len(b.trades) == 1 else 'trades'}    /    {names} "
        f"{'counterparty' if names == 1 else 'counterparties'}    /    "
        f"{sets} netting {'set' if sets == 1 else 'sets'}    /    "
        f"USD {number(r.notional)} gross notional",
    )
    p.metrics(
        [
            Metric("Adjusted value", number(r.adjusted, 2), color=tone(r.adjusted)),
            Metric("Clean MTM", number(r.clean, 2)),
            Metric("Total xVA", number(r.xva.total, 2, signed=True), color=tone(r.xva.total)),
        ],
        hero=True,
    )
    p.metrics([Metric(k, number(v, signed=True), color=tone(v)) for k, v in r.xva.items().items()])
    q = r.profile
    # Pointwise intervals for the mean. PFE quantiles describe a different risk.
    limits = q.epe_interval
    traces = [
        Trace("EPE and 95% mean interval", q.epe, TEAL, band=limits),
        Trace("ENE", q.ene, RUST, (3, 2)),
        Trace("PFE 95%", q.pfe95, BLUE),
        Trace("PFE 99%", q.pfe99, INK, (5, 3)),
    ]
    if r.gross.peak and not any(np.any(v.values) for v in traces):
        traces = [
            Trace("Gross PFE 95%", r.gross.pfe95, BLUE, (4, 2)),
            Trace("Current PFE 95%", q.pfe95, TEAL),
        ]
    peak_date = f"At {term(q.peak_time)}" if q.peak_time else "At valuation"
    line_chart(p, "Future exposure", q.times, traces, 207, peak=2 if q.peak else None)
    p.metrics(
        [
            Metric(
                "Peak PFE 95%",
                number(q.peak),
                peak_date if q.peak else "Flat at zero",
            ),
            Metric("Average EPE", number(q.average), f"Over {term(float(q.times[-1]))}"),
            Metric("Regulatory EAD", number(r.ead), "SA-CCR estimate"),
        ]
    )
    contributions = {
        name: fsum(s.xva.cva for s in r.sets.values() if s.counterparty == name) for name in r.names
    }
    ranking = sorted(contributions, key=lambda n: contributions[n])
    rows = []
    for name in ranking[:3]:
        value = contributions[name]
        share = pct(value / r.xva.cva, 1) if r.xva.cva else "n/a"
        ead = fsum(s.capital.ead for s in r.sets.values() if s.counterparty == name)
        rows.append(
            (
                short_label(name, 385, 8.1),
                share,
                number(value, signed=True),
                number(r.names[name].peak),
                number(ead),
            )
        )
    rank_label = f"Top {len(rows)} of {names} by CVA cost" if names > 3 else "Ranked by CVA cost"
    p.table(
        "Counterparty concentration",
        [("Counterparty", 205), ("CVA share", 66), ("CVA", 78), ("Peak PFE 95%", 90), ("EAD", 80)],
        rows,
        meta=rank_label if r.xva.cva else "No CVA cost",
        gap=11,
        reserve=56,
        leading=9.6,
    )
    p.note(
        f"Netting changes unsecured CVA by USD {number(r.netting_benefit, signed=True)}. "
        f"Applying the agreed collateral terms changes it by a further USD "
        f"{number(r.collateral_benefit, signed=True)}. Positive changes reduce cost.",
        color=BODY_TEXT,
        gap=7,
    )
    p.note(
        f"{r.settings.paths:,} paths   /   Seed {r.settings.seed}   /   "
        f"95% interval for total xVA   USD {number(r.uncertainty.lower, 2)} to {number(r.uncertainty.upper, 2)}"
    )


def _portfolio(p: Paper) -> None:
    r = p.r
    p.page(
        "Positions",
        "Portfolio composition",
        "Bank perspective. Notionals are in the contract currency. All valuations are in USD.",
    )
    p.metrics(
        [
            Metric("Gross notional", number(r.notional), "USD equivalent"),
            *(
                Metric(
                    label + "s",
                    number(
                        fsum(
                            t.usd_notional(r.market.spot) for t in r.book.trades if t.product == key
                        )
                    ),
                    "USD equivalent",
                )
                for key, label in PRODUCTS.items()
                if key != "SWPT" or any(t.product == key for t in r.book.trades)
            ),
        ]
    )
    rows = []
    for t in r.book.trades:
        risk = r.trades[t.id]
        frequency = "USD per EUR" if t.product == "FX" else f"{term(t.frequency)} coupons"
        if t.start and t.product == "IRS":
            frequency = f"{term(t.frequency)} from {term(t.start)}"
        rows.append(
            (
                Cell(t.id, f"{t.product} · {t.side}", bold=True),
                Cell(t.counterparty, t.netting_set),
                Cell(number(t.notional, 2), f"{t.currency} · {life(t)}"),
                Cell(number(t.strike, 6) if t.product == "FX" else pct(t.strike, 4), frequency),
                number(risk.clean),
                number(risk.standalone_cva),
            )
        )
    # Leave space for a short schedule of collateral terms on the same sheet.
    agreements = len(r.book.active)
    schedule_height = 80 + agreements * 30 if agreements <= 3 else 0
    p.table(
        "Trade register",
        [
            ("Trade / side", 91),
            ("Name / set", 101),
            ("Notional", 92),
            ("Coupon / FX", 81),
            ("Clean PV", 78),
            ("Solo CVA", 76),
        ],
        rows,
        left=2,
        meta="Maturities from valuation",
        gap=10,
        leading=10 if len(rows) > 9 else 10.8,
        reserve=30 + schedule_height,
    )
    p.note(
        "Solo CVA is the unsecured cost of each trade in isolation. Portfolio CVA reflects legal offsets and margin."
    )
    csa_rows = []
    credits = dict(r.book.credits)
    for a in r.book.active:
        c = a.csa
        terms = credits[a.counterparty]
        freq = "Daily" if c.frequency_days == 1 else f"Every {c.frequency_days}d"
        csa_rows.append(
            (
                Cell(a.name, a.counterparty, bold=True),
                Cell(freq, f"{c.mpor_days}d MPOR") if c.margined else "Unsecured",
                number(c.threshold),
                number(c.mta),
                number(c.im),
                Cell(number(terms.spread_bp, 2, signed=True) + " bp", pct(terms.recovery)),
            )
        )
    p.table(
        "Collateral and credit terms",
        [
            ("Set / name", 114),
            ("VM calls", 85),
            ("Threshold", 75),
            ("MTA", 68),
            ("IM per side", 87),
            ("CDS / recovery", 90),
        ],
        csa_rows,
        left=2,
        meta="USD cash   /   business days",
        gap=10,
        reserve=26,
    )
    p.note(
        "CDS shifts apply to the reference client curve. Each party posts the stated segregated initial margin. "
        "MPOR is the economic margin period of risk."
    )


def _market(p: Paper) -> None:
    m, s = p.r.market, p.r.settings
    model = model_for(m, s)
    p.page(
        "Pricing inputs",
        "Market assumptions",
        f"{m.available} of {len(m.quotes)} observations available. All market data in this report are synthetic.",
    )
    horizon = max(m.usd.times[-1], m.eur.times[-1])
    times = np.unique(np.concatenate([np.linspace(0, horizon, 241), m.usd.times, m.eur.times]))
    line_chart(
        p,
        "Continuously compounded zero rates",
        times,
        [
            Trace("USD SOFR", m.usd.zero(times), TEAL),
            Trace("EUR €STR", m.eur.zero(times), BLUE, (4, 2)),
        ],
        162,
        rates=True,
    )
    bank = dict(zip(m.bank.times, m.bank.spreads, strict=True))
    rows = [
        (
            term(t),
            pct(m.usd.zero(t), 3),
            pct(m.eur.zero(t), 3),
            number(m.usd.df(t), 5),
            number(m.eur.df(t), 5),
            number(m.fx_forward(t), 5),
            number(spread * 1e4, 2),
            number(bank[t] * 1e4, 2) if t in bank else "n/a",
        )
        for t, spread in zip(m.cpty.times, m.cpty.spreads, strict=True)
    ]
    p.table(
        "Curve checkpoints",
        [
            ("Term", 45),
            ("USD zero", 65),
            ("EUR zero", 65),
            ("USD DF", 60),
            ("EUR DF", 60),
            ("FX fwd", 65),
            ("Client CDS", 75),
            ("Bank CDS", 74),
        ],
        rows,
        meta="USD per EUR   /   CDS in bp",
        leading=9.7,
    )
    fits = []
    for ccy, fit, a, sigma, a_override, sigma_override in (
        ("USD SOFR", m.usd_hw, model.a_usd, model.sigma_usd, s.a_usd, s.sigma_usd),
        ("EUR €STR", m.eur_hw, model.a_eur, model.sigma_eur, s.a_eur, s.sigma_eur),
    ):
        overrides = []
        if a_override is not None:
            overrides.append("reversion")
        if sigma_override is not None:
            overrides.append("vol")
        status = "Override · " + " + ".join(overrides) if overrides else fit.status
        error = number(fit.rmse_bp, 3) if fit.rmse_bp is not None else "n/a"
        fits.append((ccy, status, number(a, 5), number(sigma * 1e4, 3), error))
    p.table(
        "Hull–White dynamics",
        [
            ("Curve", 105),
            ("Parameter source", 120),
            ("Reversion / yr", 92),
            ("Vol / bp", 90),
            ("Fit RMSE / bp", 102),
        ],
        fits,
        left=2,
        meta="Normal volatility   /   bp per root year",
        gap=9,
    )
    levels = model.spot_vol.levels
    spot_vol = pct(min(levels), 3)
    if max(levels) > min(levels):
        spot_vol += f" to {pct(max(levels), 3)}"
    fx_source = f"bootstrapped to {len(m.fx_atm.times)} ATM quotes"
    if s.fx_vol is not None:
        fx_source = "override"
    elif m.fx_atm.assumed:
        fx_source = "model assumption"
    p.note(
        f"EUR/USD spot {number(m.spot, 5)}. FX spot volatility {spot_vol} "
        f"({fx_source}). "
        f"Correlations are {number(s.rho_de, 3, signed=True)} for USD/EUR rates, "
        f"{number(s.rho_dx, 3, signed=True)} for USD rates/FX and "
        f"{number(s.rho_ex, 3, signed=True)} for EUR rates/FX. Bank recovery is {pct(s.bank_recovery)}.",
        gap=7,
    )
    p.note("RMSE measures the original swaption fit, before any parameter override.", gap=15)
    p.heading("Curve construction")
    p.note(
        "OIS discount factors use log-linear interpolation. Beyond the last quote, the final instantaneous "
        "forward rate and the final hazard rate stay constant. FX forwards use discount-factor parity with "
        "zero cross-currency basis.",
        gap=6,
    )
    if m.fx_forwards:
        point = max(m.fx_forwards, key=lambda x: abs(x.observed - x.fitted))
        p.note(
            f"The largest difference between a quoted FX forward and parity is "
            f"{number(abs(point.observed - point.fitted) * 1e4, 2)} pips at {term(point.time)}. "
            "Outright quotes serve as a diagnostic."
        )


def _method(p: Paper, ticket: bool, stresses: int, sensitivities: int) -> None:
    r, s = p.r, p.r.settings
    p.page(
        "Model governance",
        "Methodology and limits",
        f"xVA {__version__}   /   Independent research model. Outputs depend on the stated assumptions.",
    )
    p.table(
        "Run record",
        [("Setting", 130), ("Value", 389)],
        [
            ("Market", f"{r.market.as_of}   /   {r.market.source}   /   USD reporting"),
            (
                "Monte Carlo",
                f"{s.paths:,} paths   /   {s.paths // 2:,} antithetic pairs   /   Seed {s.seed}",
            ),
            (
                "Time grid",
                f"{s.steps_per_year} intervals per year plus events   /   {len(r.grid.nodes):,} report dates   /   250 business days per year",
            ),
            (
                "Sampling",
                f"{len(r.grid.times):,} simulation dates   /   {r.batches} {'batch' if r.batches == 1 else 'batches'}   /   Grid {r.run_id}",
            ),
            (
                "Funding",
                f"{number(s.funding * 1e4, 2)} bp liquidity spread   /   {number(s.im_funding * 1e4, 2)} bp IM spread",
            ),
            ("Capital proxy", f"{pct(s.capital_ratio)} of EAD   /   {pct(s.hurdle)} annual hurdle"),
            (
                "Optional analyses",
                f"Pre-trade {'included' if ticket else 'omitted'}   /   Stress cases {stresses}   /   "
                f"Sensitivity bumps {sensitivities}",
            ),
        ],
        left=2,
    )
    topics = [
        (
            "Prices and market dynamics",
            "Under the USD risk-neutral measure, each currency follows a curve-fitted one-factor Hull–White model. "
            "FX uses correlated rate integrals with a foreign-rate quanto correction. Swaps use one curve per currency, "
            "overnight coupons compounded in arrears and conditional bond prices. European swaptions have a closed form "
            "in the same model and settle into the swap. The grid uses year fractions without holiday calendars.",
        ),
        (
            "Exposure and collateral",
            "Trades net path by path within each legal set. Two-way VM accrues at the USD cash rate and respects the call "
            "schedule, threshold and minimum transfer. Close-out includes unpaid cash flows during the margin period. "
            "Segregated IM is fixed in cash. The model omits dynamic SIMM.",
        ),
        (
            "Credit and the sign of value",
            "CDS spreads with quarterly premium dates imply piecewise-constant hazards. Defaults are independent of market "
            "factors and of one another. First-to-default weights apply to one discounted exposure per interval. CVA lowers bank "
            "value and DVA raises it. The base case excludes wrong-way risk.",
        ),
        (
            "Internal charges and capital",
            "FVA charges liquidity on positive funding needs after VM. MVA charges posted IM. KVA allocates current EAD "
            "by gross supervisory add-ons after same-schedule offsets, with positive clean marks as weight floors. "
            "Each share runs down linearly to maturity. All three charges are policy assumptions.",
        ),
        (
            "Precision and interpretation",
            "Pointwise intervals use a Student distribution on independent antithetic pair means. They exclude model, calibration, grid "
            "and legal uncertainty. Quantiles can be unstable for small path counts. Totals use full precision before rounding. "
            "SA-CCR assumes liquid bilateral trades, enforceable netting, one CSA at most per set and no prolonged disputes.",
        ),
    ]
    for title, body in topics:
        p.require(86)
        p.heading(title)
        p.note(body, color=BODY_TEXT, gap=14)
    p.require(22)
    x = LEFT
    for label, url in (
        (
            "Basel CRE52",
            "https://www.bis.org/committees/bcbs/basel-framework/standard/cre/52/inforce/2023-01-01/published/2020-06-05",
        ),
        (
            "Basel CRE99",
            "https://www.bis.org/committees/bcbs/basel-framework/standard/cre/99/inforce/2023-01-01/published/2020-03-27",
        ),
        ("Project repository", "https://github.com/L-A-Furjes/xva-calculator"),
    ):
        p.write(x, p.y + 9, label, 8.5, TEAL)
        width = measure(label, 8.5)
        p.line(x, p.y + 11, x + width, p.y + 11, TEAL)
        p.c.linkURL(url, (x, HEIGHT - p.y - 12, x + width, HEIGHT - p.y))
        x += width + 23


def pdf_report(
    result: Result,
    deal: Deal | None = None,
    stresses: Sequence[Impact] = (),
    sensitivities: Sequence[Impact] = (),
) -> bytes:
    """Render a report in memory. Reject all uploaded market data before opening a canvas."""
    validate_report(result, deal, stresses, sensitivities, format_name="PDF")
    with _RENDER_LOCK:
        doc = Paper(result)
        _summary(doc)
        _portfolio(doc)
        _market(doc)
        exposure(doc)
        adjustments(doc)
        if deal:
            deal_page(doc, deal)
        if stresses:
            risk_page(doc, stresses, sensitivities=False)
        if sensitivities:
            risk_page(doc, sensitivities, sensitivities=True)
        capital(doc)
        _method(doc, deal is not None, len(stresses), len(sensitivities))
        return doc.finish()
