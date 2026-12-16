"""Explicit source transitions. Only the built-in synthetic demo is globally cached."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import streamlit as st

from xva_app.design import Metric, cell, note, pct, stamp, stats, table, title
from xva_app.state import Workspace, update
from xva_core.curves import (
    CUSTOM,
    DEMO,
    SNAPSHOT,
    Market,
    custom_template,
    historical_estimate,
    historical_template,
    load_custom,
    load_snapshot,
    synthetic_market,
)
from xva_core.domain import Settings
from xva_core.engine.credit import model_for
from xva_core.portfolios import preset


def local_enabled() -> bool:
    """An explicit local opt-in and a loopback listener are both required."""
    return st.get_option("server.address") in ("127.0.0.1", "::1", "localhost") and bool(
        os.environ.get("XVA_SNAPSHOT_PATH") or os.environ.get("XVA_LOCAL_MARKET") == "1"
    )


def snapshot_bytes() -> bytes:
    if not local_enabled() or not os.environ.get("XVA_SNAPSHOT_PATH"):
        raise ValueError("No local workbook is configured.")
    try:
        path = Path(os.environ["XVA_SNAPSHOT_PATH"]).expanduser()
        if (
            path.suffix.lower() != ".xlsx"
            or not path.is_file()
            or path.stat().st_size > 4 * 1024**2
        ):
            raise ValueError("Select a readable .xlsx file up to 4 MiB.")
        return path.read_bytes()
    except OSError:
        raise ValueError(
            "Workbook unavailable. Check your local file setting or select a file."
        ) from None


def quality(market: Market) -> None:
    families = {
        "OIS_USD": "SOFR OIS",
        "OIS_EUR": "€STR OIS",
        "FX_SPOT": "EUR/USD",
        "FX_FORWARD": "FX forwards",
        "FX_VOL": "FX ATM vol",
        "CDS_CP": "Client CDS",
        "CDS_BANK": "Bank CDS",
        "SWAPTION_SOFR": "SOFR swaptions",
        "SWAPTION_ESTR": "€STR swaptions",
        "SWAPTION_USD": "USD swaptions",
        "SWAPTION_EUR_IBOR": "EUR IBOR swaptions",
    }
    pending = sum(v.pending for v in market.quality)
    title("Market data quality", tag=stamp(market.as_of))
    stats(
        Metric("Available", f"{market.available} / {len(market.quotes)}", tone="accent"),
        Metric("Missing", str(len(market.quotes) - market.available)),
        Metric("Pending review", str(pending)),
    )
    rows = []
    for q in market.quality:
        rows.append(
            (
                families[q.family],
                f"{q.available} / {q.rows}",
                q.pending,
                cell(q.use, "muted" if q.use in ("Missing", "IBOR display only") else ""),
            )
        )
    table(["Quote family", "Available", "Pending", "Use"], rows, left=(0, 3), height=408)
    if market.warnings:
        for msg in market.warnings:
            note(msg, "warn")
    else:
        note(
            "All required families passed the mechanical checks. Source conventions remain the user’s responsibility.",
            "rule",
        )


def activate(ws: Workspace, m: Market, keep_shifts: bool) -> None:
    b = ws.book
    if not keep_shifts:
        b = replace(
            b, credits=tuple((name, replace(terms, spread_bp=0.0)) for name, terms in b.credits)
        )
    s = replace(
        ws.settings,
        a_usd=None,
        a_eur=None,
        sigma_usd=None,
        sigma_eur=None,
        fx_vol=None,
        fit_fx=False,
    )
    update(ws, market=m, book=b, settings=s, message=m.source + " applied")


def sources(ws: Workspace) -> None:
    left, right = st.columns([1, 1.48])
    with left, st.container(key="panel-source-switch"):
        title("Market source", "Active · " + ws.market.source)
        modes = [DEMO, SNAPSHOT, CUSTOM]
        local = local_enabled()
        choice = st.selectbox(
            "Load a market",
            modes,
            index=modes.index(ws.market.source),
            key=f"load-market-{ws.revision}",
        )
        if choice == DEMO:
            note(
                "The demo is generated independently and runs offline. Resetting creates a fresh cross-asset portfolio "
                "with default credit, funding, model and simulation settings."
            )
            if st.button("Reset synthetic demo", key="fresh-demo", type="primary", width="stretch"):
                m = synthetic_market()
                update(
                    ws,
                    market=m,
                    settings=Settings(),
                    book=preset("Cross-asset", m),
                    historical=False,
                    message="Synthetic demo restored",
                )
        elif choice == SNAPSHOT and not local:
            note("Private workbook import is disabled on this server.", "warn")
            note(
                "On a trusted local machine set XVA_LOCAL_MARKET=1 and launch Streamlit with "
                "--server.address=127.0.0.1. The public deployment has no workbook access."
            )
        else:
            local_file = choice == SNAPSHOT
            ready = local_file and bool(os.environ.get("XVA_SNAPSHOT_PATH"))
            blob = None
            if local_file:
                note(
                    "Read the Export sheet, starting at row 5. Values must already be in the declared decimal units. "
                    "IBOR swaptions stay outside the overnight calibration."
                )
                if ready:
                    ready = (
                        st.radio("Workbook", ["Configured file", "Select file"], horizontal=True)
                        == "Configured file"
                    )
                if not ready:
                    blob = st.file_uploader(
                        "Private snapshot", type=["xlsx"], key=f"snapshot-{ws.revision}"
                    )
            else:
                note(
                    "Use approved data only. The file is sent to this server for pricing. "
                    "Run confidential inputs on a trusted local machine.",
                    "warn",
                )
                st.download_button(
                    "Synthetic CSV template",
                    custom_template(),
                    "market-template.csv",
                    "text/csv",
                    on_click="ignore",
                )
                blob = st.file_uploader(
                    "Custom quote table", type=["csv", "xlsx"], key=f"custom-quotes-{ws.revision}"
                )
            keep = st.checkbox(
                "Retain name-specific CDS shifts",
                value=False,
                key="keep-bases",
                help="Otherwise every counterparty uses the reference CDS strip with its own recovery.",
            )
            note(
                "The book keeps its strikes, remaining terms, CSAs and recoveries. Inputs are reinterpreted at the new date "
                "without ageing the contracts. Rate and FX volatility overrides are cleared. Report downloads are disabled."
            )
            if st.button(
                "Validate and apply",
                key="apply-market",
                type="primary",
                disabled=not (ready or blob is not None),
                width="stretch",
            ):
                try:
                    with st.spinner("Checking quotes, bootstrapping curves and fitting dynamics…"):
                        if ready:
                            raw = snapshot_bytes()
                        elif blob is not None:
                            raw = blob.getvalue()
                        else:
                            raise ValueError("Select a market file first.")
                        m = load_snapshot(raw) if local_file else load_custom(raw)
                    activate(ws, m, keep)
                except (ValueError, ArithmeticError) as exc:
                    note(f"Import rejected. {exc}", "warn")
        with st.expander("Units and date checks"):
            note(
                "Rates, spreads and annualised volatilities are decimals. EUR/USD uses USD per EUR. "
                "An outright differs from forward points. The quote tenor drives model time. Dates are checked against nominal terms."
            )
            note(
                "Market dates do not define full holiday, spot, fixing or accrual calendars. "
                "A passed check does not validate instrument conventions."
            )
    with right, st.container(key="panel-quality"):
        quality(ws.market)


def history(ws: Workspace) -> None:
    title(
        "Historical estimation", "Annualised, physical-measure proxies using 250 weekdays per year."
    )
    note(
        "History files go to this server. Use only approved files, or try the synthetic example. "
        "Each series requires date and rate columns. FX is a USD-per-EUR level."
    )
    source = st.segmented_control(
        "History",
        ["Synthetic example", "My files"],
        default="Synthetic example",
        required=True,
        label_visibility="collapsed",
        key="filter-history",
    )
    percent = True
    if source == "Synthetic example":
        files = historical_template()
    else:
        percent = (
            st.radio("USD and EUR rate units", ["Percent", "Decimal"], horizontal=True) == "Percent"
        )
        uploads = [
            st.file_uploader(
                n + " history", type=["csv", "xlsx"], key="hist-" + n + "-" + str(ws.revision)
            )
            for n in ("USD", "EUR", "FX")
        ]
        usd_file, eur_file, fx_file = uploads
        if usd_file is None or eur_file is None or fx_file is None:
            note(
                "Choose all three series. Levels are aligned on common weekdays. Missing rows are never filled."
            )
            return
        files = usd_file.getvalue(), eur_file.getvalue(), fx_file.getvalue()
    try:
        h = historical_estimate(*files, rate_percent=percent)
    except ValueError as exc:
        note(str(exc), "warn")
        return
    note(f"{stamp(h.start)} to {stamp(h.end)} · {h.changes} aligned changes")
    table(
        ["Factor", "Annual σ", "Paired with", "Correlation"],
        [
            ("USD rate", f"{h.sigma_usd * 1e4:.2f} bp", "EUR rate", f"{h.rho_de:+.3f}"),
            ("EUR rate", f"{h.sigma_eur * 1e4:.2f} bp", "FX", f"{h.rho_ex:+.3f}"),
            ("FX spot", pct(h.fx_vol), "USD rate", f"{h.rho_dx:+.3f}"),
        ],
        left=(0, 2),
    )
    for warning in h.warnings:
        note(warning, "warn")
    note(
        "These are sample changes in rate levels and log FX. Using realised correlations as risk-neutral inputs is an assumption. "
        "Volatility estimates remain diagnostic. The correlation override locks report downloads until a clean reset."
    )
    if st.button("Apply estimated correlations", key="apply-history", width="stretch"):
        update(
            ws,
            settings=replace(ws.settings, rho_de=h.rho_de, rho_dx=h.rho_dx, rho_ex=h.rho_ex),
            historical=True,
            message="Historical correlation proxy applied",
        )


def model(ws: Workspace) -> None:
    dynamics = model_for(ws.market, ws.settings)
    left, right = st.columns([1, 1.16])
    with left, st.container(key="panel-model-controls"):
        title("Pricing assumptions", tag="Risk-neutral")
        note(
            "The fitted or assumed market parameters are shown under Swaptions. Any manual override takes precedence."
        )
        with st.form(f"overrides-{ws.revision}", border=False):
            a, b = st.columns(2)
            ax = a.number_input(
                "USD mean reversion", 0.0001, 4.0, float(dynamics.a_usd), step=0.005, format="%.6f"
            )
            ay = b.number_input(
                "EUR mean reversion", 0.0001, 4.0, float(dynamics.a_eur), step=0.005, format="%.6f"
            )
            a, b = st.columns(2)
            sx = a.number_input(
                "USD σ (bp/√Y)",
                0.0,
                40000.0,
                float(dynamics.sigma_usd * 1e4),
                step=1.0,
                format="%.4f",
            )
            sy = b.number_input(
                "EUR σ (bp/√Y)",
                0.0,
                40000.0,
                float(dynamics.sigma_eur * 1e4),
                step=1.0,
                format="%.4f",
            )
            fx = st.number_input(
                "FX diffusion (%)",
                0.0,
                400.0,
                float(dynamics.fx_vol * 100),
                step=0.1,
                format="%.4f",
            )
            if st.form_submit_button("Apply manual parameters", type="primary", width="stretch"):
                s = replace(
                    ws.settings,
                    a_usd=ax,
                    a_eur=ay,
                    sigma_usd=sx / 1e4,
                    sigma_eur=sy / 1e4,
                    fx_vol=fx / 100,
                    fit_fx=False,
                )
                update(ws, settings=s, message="Model overrides applied")
        if st.button("Restore market parameters", width="stretch"):
            update(
                ws,
                settings=replace(
                    ws.settings,
                    a_usd=None,
                    a_eur=None,
                    sigma_usd=None,
                    sigma_eur=None,
                    fx_vol=None,
                    fit_fx=False,
                ),
                message="Pricing dynamics restored",
            )
        title("Brownian correlation", tag="USD measure")
        s = ws.settings
        table(
            ["", "USD", "EUR", "FX"],
            [
                ("USD", "1.000", f"{s.rho_de:+.3f}", f"{s.rho_dx:+.3f}"),
                ("EUR", f"{s.rho_de:+.3f}", "1.000", f"{s.rho_ex:+.3f}"),
                ("FX", f"{s.rho_dx:+.3f}", f"{s.rho_ex:+.3f}", "1.000"),
            ],
        )
        note(
            "Use Settings to edit the correlations jointly. Positive semidefiniteness is checked before pricing."
        )
    with right, st.container(key="panel-history"):
        history(ws)
