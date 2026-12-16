"""Frozen market and calibration data, effective settings and importable terms."""

from __future__ import annotations

import math
from dataclasses import asdict

from xlsxwriter import Workbook
from xlsxwriter.utility import xl_rowcol_to_cell

from xva_core import __version__
from xva_core.curves import CreditCurve
from xva_core.domain import Credit
from xva_core.engine.credit import credit_curves, model_for
from xva_core.engine.results import Result
from xva_core.pricing import fx_forward_vol
from xva_core.storage import HEADERS

from .excel_style import (
    AMOUNT,
    BPS,
    INTEGER,
    PERCENT,
    PRICE,
    RATE,
    TEAL,
    YEARS,
    Cell,
    Formula,
    Tab,
    money_width,
    width,
)

_CRE52 = (
    "https://www.bis.org/committees/bcbs/basel-framework/standard/cre/52/"
    "inforce/2023-01-01/published/2020-06-05"
)


def assumptions(book: Workbook, result: Result) -> None:
    m, s = result.market, result.settings
    model = model_for(m, s)
    tab = Tab(
        book,
        result,
        "Assumptions",
        "Run record and effective pricing assumptions",
        [33, 25, 3, 110],
    )
    tab.header(5, ("Parameter", "Value"))
    tab.header(5, ("Interpretation",), col=4)

    def block(start: int, rows: list[tuple[str, Cell, str | None, str]]) -> None:
        for i, (name, value, fmt, note) in enumerate(rows, start):
            tab.row(i, (name, value), (None, fmt))
            tab.note(i, note, 4)

    block(
        6,
        [
            ("Monte Carlo paths", s.paths, INTEGER, "USD pricing measure with antithetic sampling"),
            (
                "Independent pairs",
                Formula("C6/2", s.paths // 2),
                INTEGER,
                "Pair means determine the Student 95% confidence intervals.",
            ),
            ("Random seed", s.seed, INTEGER, "Identical draws within each comparison"),
            (
                "Intervals per year",
                s.steps_per_year,
                INTEGER,
                "Trade events and credit knots supplement the regular grid.",
            ),
            (
                "Report dates",
                len(result.grid.nodes),
                INTEGER,
                "Includes valuation and final settlement",
            ),
            ("Simulation batches", result.batches, INTEGER, "Exact quantiles pool all batches."),
            (
                "Horizon in years",
                float(result.profile.times[-1]),
                PRICE,
                "Year fractions replace calendar dates.",
            ),
            ("Grid ID", result.run_id, None, "Fingerprint of event times, path count and seed"),
            (
                "Simulation dates",
                len(result.grid.times),
                INTEGER,
                "Includes observations for calls and margin close-out",
            ),
            ("Engine version", __version__, None, "xva-core"),
        ],
    )
    tab.section(17, "Credit and transfer pricing")
    block(
        18,
        [
            (
                "Bank recovery",
                s.bank_recovery,
                PERCENT,
                "Recovery is constant across maturities. Client terms are on Credit.",
            ),
            (
                "Liquidity spread in bp",
                s.funding * 1e4,
                BPS,
                "FVA charges positive funding needs after VM, excluding bank default.",
            ),
            (
                "IM funding spread in bp",
                s.im_funding * 1e4,
                BPS,
                "MVA charges the bank's own segregated initial margin.",
            ),
            (
                "Capital ratio",
                s.capital_ratio,
                PERCENT,
                "KVA uses linear EAD run-off by schedule after offsets, with positive MTM weight floors.",
            ),
            ("Annual hurdle", s.hurdle, PERCENT, "Internal return required on allocated capital"),
        ],
    )
    tab.section(23, "Joint rate and FX dynamics")

    def origin(override: float | None, status: str) -> str:
        return "User override" if override is not None else status

    horizon = max(t.maturity for t in result.book.trades)
    fx_variance = sum(
        level**2 * (stop - start) for start, stop, level in model.spot_vol.steps(horizon)
    )
    fx_source = "Model assumption"
    if not m.fx_atm.assumed:
        fx_source = f"Bootstrapped to {len(m.fx_atm.times)} ATM quotes. See Market."

    block(
        24,
        [
            (
                "EUR/USD spot",
                m.spot,
                PRICE,
                "USD per EUR. Discount-factor parity assumes zero cross-currency basis.",
            ),
            (
                "FX spot volatility",
                (fx_variance / horizon) ** 0.5,
                RATE,
                f"Average to {horizon:g}Y. " + origin(s.fx_vol, fx_source),
            ),
            (
                "USD mean reversion",
                model.a_usd,
                PRICE,
                origin(s.a_usd, m.usd_hw.status) + " per year",
            ),
            (
                "EUR mean reversion",
                model.a_eur,
                PRICE,
                origin(s.a_eur, m.eur_hw.status) + " per year",
            ),
            (
                "USD normal volatility",
                model.sigma_usd,
                RATE,
                origin(s.sigma_usd, m.usd_hw.status) + " per square-root year",
            ),
            (
                "EUR normal volatility",
                model.sigma_eur,
                RATE,
                origin(s.sigma_eur, m.eur_hw.status) + " per square-root year",
            ),
            ("USD and EUR rates", s.rho_de, BPS, "Correlation of rate shocks"),
            ("USD rates and FX", s.rho_dx, BPS, "Correlation of USD rate and EUR/USD shocks"),
            ("EUR rates and FX", s.rho_ex, BPS, "Correlation of EUR rate and EUR/USD shocks"),
        ],
    )
    tab.section(34, "Method and limitations")
    for i, (label, text) in enumerate(
        (
            (
                "Rates",
                "One Hull–White factor and a single OIS curve per currency. The EUR drift includes a quanto adjustment.",
            ),
            (
                "Default",
                "Independent defaults and market factors. First-to-default weights apply to one discounted loss per interval.",
            ),
            (
                "Collateral",
                "Cash VM accrues at the USD rate. Close-out includes interim cash flows. Segregated IM is fixed.",
            ),
            (
                "Capital",
                "Liquid bilateral IRS and FX forwards. One cash agreement per set. Regulatory EAD is indicative.",
            ),
            (
                "Uncertainty",
                "Sampling limits exclude model, calibration, legal and time-grid error. Small samples weaken tail estimates.",
            ),
            (
                "Workbook",
                "Formulas update totals. Reprice edited Portfolio terms in the app to refresh paths and valuations.",
            ),
        ),
        35,
    ):
        tab.row(i, (label,))
        tab.row(i, (text,), col=4)
    tab.row(42, ("Capital methodology",))
    tab.sheet.write_url("C42", _CRE52, tab.fmt(underline=True, font_color=TEAL), "Basel CRE52")
    tab.note(
        42,
        "Basel Committee on Banking Supervision, standardised approach to counterparty credit risk",
        4,
    )
    tab.row(43, ("Valuation ID",))
    tab.row(43, (result.valuation_id,), col=4)


def market(book: Workbook, result: Result) -> None:
    m = result.market
    model = model_for(m, result.settings)
    tab = Tab(
        book,
        result,
        "Market",
        "Synthetic discount curves and model diagnostics",
        [29, 21, 21, 19, 19, 19, 19, 19],
        freeze=0,
    )
    tab.header(
        5,
        (
            "Term (yr)",
            "USD SOFR",
            "EUR €STR",
            "USD DF",
            "EUR DF",
            "USD zero",
            "EUR zero",
            "FX parity",
        ),
    )
    usd = dict(zip(m.usd.times, m.usd.rates, strict=True))
    eur = dict(zip(m.eur.times, m.eur.rates, strict=True))
    times = sorted(usd.keys() | eur.keys())
    fx = len(times) + 7
    tab.row(fx, ("Spot in USD per EUR", Formula("Assumptions!C24", m.spot)), (None, PRICE))
    tab.note(
        fx, "Annual OIS rates, log-linear discount factors and continuously compounded zeros.", 4
    )
    for i, t in enumerate(times, 6):
        tab.row(
            i,
            (
                t,
                usd.get(t),
                eur.get(t),
                m.usd.df(t),
                m.eur.df(t),
                m.usd.zero(t),
                m.eur.zero(t),
                Formula(f"$C${fx}*F{i}/E{i}", m.fx_forward(t)),
            ),
            (PRICE, RATE, RATE, PRICE, PRICE, RATE, RATE, PRICE),
        )

    tab.section(fx + 2, "EUR/USD forwards and ATM volatilities")
    tab.sheet.set_row(fx + 2, 6)
    tab.header(
        fx + 4,
        (
            "Term (yr)",
            "Forward",
            "Parity",
            "Gap (pips)",
            "ATM vol",
            "Model vol",
            "Gap (pp)",
            "Spot vol",
        ),
    )
    forwards = {point.time: point.observed for point in m.fx_forwards}
    vols = {} if m.fx_atm.assumed else dict(zip(m.fx_atm.times, m.fx_atm.vols, strict=True))
    maturities = sorted(forwards.keys() | vols.keys())
    for i, term in enumerate(maturities, fx + 5):
        fwd, vol = forwards.get(term), vols.get(term)
        parity, implied = m.fx_forward(term), fx_forward_vol(model, term)
        tab.row(
            i,
            (
                term,
                fwd,
                parity,
                Formula(f"(D{i}-C{i})*10000", (parity - fwd) * 1e4) if fwd is not None else None,
                vol,
                implied,
                Formula(f"(G{i}-F{i})*100", (implied - vol) * 100) if vol is not None else None,
                float(model.spot_vol.at(math.nextafter(term, 0))),
            ),
            (PRICE, PRICE, PRICE, BPS, RATE, RATE, BPS, RATE),
        )
    end = fx + 5 + len(maturities)
    tab.note(
        end,
        "Gaps are model minus market. Model volatility includes stochastic rates. Blank quotes are unavailable."
        if maturities
        else "No FX forwards or ATM volatilities were available.",
    )
    tab.section(
        end + 2,
        "Hull–White fit before overrides with annual reversion and normal volatility in bp per square-root year",
    )
    tab.sheet.set_row(end + 2, 6)
    tab.header(
        end + 4, ("Currency", "Basis", "Source", "Points", "Reversion", "Sigma (bp)", "RMSE (bp)")
    )
    for i, (currency, fit) in enumerate((("USD", m.usd_hw), ("EUR", m.eur_hw)), end + 5):
        tab.row(
            i,
            (
                currency,
                fit.basis,
                fit.status,
                sum(p.fitted is not None for p in fit.points),
                fit.a,
                fit.sigma * 1e4,
                fit.rmse_bp,
            ),
            (None, None, None, INTEGER, PRICE, BPS, BPS),
        )


def credit(book: Workbook, result: Result) -> None:
    tab = Tab(
        book,
        result,
        "Credit",
        "Repriced CDS spreads and marginal survival curves",
        [width(result.names, 23), 19, 19, 18, 18, 18, 18, 18, 18, 18],
    )
    tab.header(
        5,
        (
            "Reference",
            "Role",
            "Term (yr)",
            "Shift (bp)",
            "Recovery",
            "CDS (bp)",
            "Fit (bp)",
            "Hazard",
            "Survival",
            "Cum. PD",
        ),
    )
    fits: dict[Credit, tuple[CreditCurve, CreditCurve]] = {}
    row = 6

    def append(name: str, role: str, curve: CreditCurve, shift: float) -> None:
        nonlocal row
        for t, spread, fit, hazard in zip(
            curve.times, curve.spreads, curve.fitted, curve.hazards, strict=True
        ):
            survival = curve.survival(t)
            tab.row(
                row,
                (
                    name,
                    role,
                    t,
                    shift,
                    curve.recovery,
                    spread * 1e4,
                    fit * 1e4,
                    hazard,
                    survival,
                    Formula(f"1-J{row}", 1 - survival),
                ),
                (None, None, YEARS, BPS, PERCENT, BPS, BPS, RATE, RATE, RATE),
            )
            row += 1

    terms = dict(result.book.credits)
    for name in result.names:
        c = terms[name]
        if c not in fits:
            fits[c] = credit_curves(result.market, c, result.settings)
        client, bank = fits[c]
        if row == 6:
            append("Bank", "Own", bank, 0.0)
        append(name, "Client", client, c.spread_bp)
    tab.filter(row - 1)
    tab.note(
        row + 1,
        "Each parallel shift applies to the reference client strip before calibration. CDS and fit show shifted and repriced spreads.",
    )
    tab.note(
        row + 2,
        "Hazard is annual and constant over the preceding interval. Cumulative default probability uses standalone survival.",
    )


def portfolio(book: Workbook, result: Result) -> dict[bytes, bytes]:
    """Keep row 5 and all following rows in exactly the public import schema."""
    trades = result.book.trades
    w = max(21, money_width(result))
    tab = Tab(
        book,
        result,
        "Portfolio",
        "Portfolio terms for reimport",
        [
            width((t.id for t in trades), 18),
            15,
            width(result.names, 22),
            width(result.sets, 19),
            16,
            w,
            16,
            17,
            16,
            18,
            16,
            16,
            16,
            w,
            w,
            24,
            19,
            w,
            18,
            16,
        ],
        freeze=1,
        raw=True,
    )
    tab.note(
        3,
        "Use row 5 as the header. Rates are decimals, times are years and margin amounts are USD.",
        2,
    )
    tab.header(5, HEADERS, col=0)
    credits = dict(result.book.credits)
    precise: dict[bytes, bytes] = {}
    for i, t in enumerate(trades, 6):
        terms = (
            asdict(t)
            | asdict(result.book.agreement(t.netting_set).csa)
            | asdict(credits[t.counterparty])
        )
        formats = (
            None,
            None,
            None,
            None,
            None,
            AMOUNT,
            PRICE,
            PRICE if t.product == "FX" else RATE,
            "+0;-0;0",
            PRICE,
            PRICE,
            None,
            None,
            AMOUNT,
            AMOUNT,
            INTEGER,
            INTEGER,
            AMOUNT,
            BPS,
            RATE,
        )
        tab.row(i, tuple(terms[field] for field in HEADERS), formats, col=0)
        # Some double-precision strikes need one more digit than the writer's
        # 16 significant figures for a lossless Python-to-Python round trip.
        for j, field in enumerate(HEADERS):
            number = terms[field]
            if isinstance(number, float) and number != float(f"{number:.16g}"):
                precise[xl_rowcol_to_cell(i - 1, j).encode()] = repr(float(number)).encode()
    tab.filter(5 + len(trades))
    return precise
