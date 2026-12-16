"""Generate all report formats in memory against a single valuation snapshot."""

from __future__ import annotations

import streamlit as st

from xva_app.design import note, stamp, title, usd
from xva_app.scenarios import scenarios
from xva_app.state import Workspace, get_deal
from xva_core.storage import portfolio_csv, profile_csv, scenario_json

MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


@st.dialog("Export valuation", width="large")
def exports(ws: Workspace) -> None:
    if ws.restricted:
        title("Private data in use")
        note(
            "Reports, scenarios and position downloads are unavailable in this session. "
            "Reset to a new synthetic demo in Market data to restore public exports.",
            "warn",
        )
        return
    r = ws.result
    suffix = f"{ws.market.as_of}-{r.valuation_id[:8]}"
    title(
        ws.book.name,
        f"Synthetic Demo · {stamp(ws.market.as_of)} · {ws.settings.paths:,} paths · seed {ws.settings.seed}",
        tag="USD",
    )
    note(
        f"Clean {usd(r.clean, full=True)}  ·  xVA {usd(r.xva.total, full=True, signed=True)}  ·  Adjusted {usd(r.adjusted, full=True)}"
    )
    a, b, c = st.columns(3)
    with a:
        with_deal = st.checkbox(
            "Deal pricing",
            value=not bool(ws.ticket_error),
            disabled=bool(ws.ticket_error),
            key="package-deal",
        )
    with b:
        with_stresses = st.checkbox("Stress scenarios", value=True, key="package-stress")
    with c:
        with_sens = st.checkbox("Sensitivities", value=True, key="package-greeks")
    if ws.ticket_error:
        with_deal = False
        note("Correct the pending deal ticket before including it in a report.", "warn")
    if with_deal:
        if ws.deal or ws.draft:
            if ws.deal:
                t = ws.deal.trade
            else:
                assert ws.draft
                t = ws.draft[1]
            note(
                f"Proposal {t.id} · {t.counterparty} · {t.side} · {t.notional:,.2f} {t.currency} · {t.maturity:g} years"
            )
        else:
            note(
                "The report will include the default five-year USD payer proposal. Edit it under Deal pricing."
            )
    if with_stresses or with_sens:
        note(
            "Missing scenarios will be priced using all selected paths. Subsequent downloads reuse this session’s results."
        )
    if st.button(
        "Prepare PDF and Excel", type="primary", icon=":material/description:", key="make-package"
    ):
        from xva_core.reporting import excel_report, pdf_report

        try:
            deal = get_deal(ws) if with_deal else None
            stress = scenarios(ws, "Stresses") if with_stresses else ()
            greeks = scenarios(ws, "Sensitivities") if with_sens else ()
            for family, include in (("Stresses", with_stresses), ("Sensitivities", with_sens)):
                if include and ws.failures[family]:
                    raise ValueError(
                        f"{family} incomplete. {ws.failures[family][0]} Review the shock or omit that section."
                    )
            with st.spinner("Reconciling and formatting both reports…"):
                pdf = pdf_report(r, deal, stress, greeks)
                excel = excel_report(r, deal, stress, greeks)
                st.session_state.package = (
                    (suffix, with_deal, with_stresses, with_sens),
                    pdf,
                    excel,
                )
        except (ValueError, ArithmeticError) as exc:
            note(str(exc), "warn")
    package = st.session_state.get("package")
    if package and package[0] == (suffix, with_deal, with_stresses, with_sens):
        a, b = st.columns(2)
        a.download_button(
            "Download PDF",
            package[1],
            f"xva-{suffix}.pdf",
            "application/pdf",
            icon=":material/download:",
            width="stretch",
            on_click="ignore",
        )
        b.download_button(
            "Download Excel",
            package[2],
            f"xva-{suffix}.xlsx",
            MIME,
            icon=":material/download:",
            width="stretch",
            on_click="ignore",
        )
    st.divider()
    title(
        "Data and replay",
        "In local file mode, restore the base portfolio and settings from JSON through Portfolio → Import. "
        "The proposal and computed scenarios remain separate.",
    )
    a, b, c = st.columns(3)
    a.download_button(
        "Positions CSV",
        portfolio_csv(ws.book),
        f"positions-{suffix}.csv",
        "text/csv",
        width="stretch",
        on_click="ignore",
    )
    b.download_button(
        "Exposure CSV",
        profile_csv(r),
        f"exposure-{suffix}.csv",
        "text/csv",
        width="stretch",
        on_click="ignore",
    )
    c.download_button(
        "Scenario JSON",
        scenario_json(ws.book, ws.settings, ws.market),
        f"scenario-{suffix}.json",
        "application/json",
        width="stretch",
        on_click="ignore",
    )
    note("The documents include trade IDs and counterparty names. Check labels before sharing.")
