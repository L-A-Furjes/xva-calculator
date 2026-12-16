"""Navigation and run-level controls shared across the desk."""

from dataclasses import replace
from html import escape

import streamlit as st

from xva_app.design import brand, note, stamp, title
from xva_app.state import VIEWS, Workspace, update
from xva_core.portfolios import PRESETS, preset


@st.dialog("Simulation settings", width="large")
def simulation_settings(ws: Workspace) -> None:
    s = ws.settings
    note(
        "Use 512 paths for a quick check, 2,048 for the demo or 8,192 and above for a deeper run. "
        "The grid adds payments, resets, collateral calls and close-out dates."
    )
    with st.form("run-parameters", border=False):
        a, b, c = st.columns(3)
        paths = sorted({512, 1024, 2048, 4096, 8192, 16384, s.paths})
        counts = sorted({4, 12, 24, 52, s.steps_per_year})
        n = a.selectbox(
            "Antithetic paths", paths, index=paths.index(s.paths), format_func=lambda x: f"{x:,}"
        )
        seed = b.number_input("Random seed", 0, 2**32 - 1, s.seed)
        freq = c.selectbox("Intervals per year", counts, index=counts.index(s.steps_per_year))
        title("Credit and transfer pricing")
        a, b, c = st.columns(3)
        funding = a.number_input(
            "Liquidity spread (bp)", 0.0, 10000.0, float(s.funding * 1e4), step=1.0
        )
        im = b.number_input("IM funding (bp)", 0.0, 10000.0, float(s.im_funding * 1e4), step=1.0)
        rec = c.number_input("Bank recovery (%)", 0.0, 99.0, float(s.bank_recovery * 100))
        a, b = st.columns(2)
        capital = a.number_input("Capital / EAD (%)", 0.0, 100.0, float(s.capital_ratio * 100))
        hurdle = b.number_input("Capital hurdle (%)", 0.0, 100.0, float(s.hurdle * 100))
        title(
            "Brownian correlations",
            "USD rate, EUR rate and EUR/USD spot under the domestic measure.",
        )
        a, b, c = st.columns(3)
        de = a.number_input("USD / EUR rates", -1.0, 1.0, float(s.rho_de), step=0.01, format="%.3f")
        dx = b.number_input("USD rate / FX", -1.0, 1.0, float(s.rho_dx), step=0.01, format="%.3f")
        ex = c.number_input("EUR rate / FX", -1.0, 1.0, float(s.rho_ex), step=0.01, format="%.3f")
        if st.form_submit_button("Apply and run", type="primary"):
            params = replace(
                s,
                paths=n,
                seed=seed,
                steps_per_year=freq,
                funding=funding / 1e4,
                im_funding=im / 1e4,
                bank_recovery=rec / 100,
                capital_ratio=capital / 100,
                hurdle=hurdle / 100,
                rho_de=de,
                rho_dx=dx,
                rho_ex=ex,
            )
            update(ws, settings=params, message="Simulation complete")


def _close_demos() -> None:
    st.session_state["book"] = False


def _mobile_view(key: str) -> None:
    st.session_state.view = st.session_state[key]


def shell(ws: Workspace) -> str:
    with st.container(key="mast", horizontal=True, vertical_alignment="center", gap="medium"):
        brand()
        page = st.pills(
            "Workspace",
            VIEWS,
            key="view",
            required=True,
            default=VIEWS[0],
            label_visibility="collapsed",
            width="stretch",
            wrap=False,
            bind="query-params",
        )
        key = "compact-" + str(page)
        with st.container(key="nav-small", width=169):
            st.selectbox(
                "Go to",
                VIEWS,
                index=VIEWS.index(str(page)),
                key=key,
                on_change=_mobile_view,
                args=(key,),
                label_visibility="collapsed",
            )
    r = ws.result
    with st.container(key="tools", horizontal=True, vertical_alignment="center", gap="small"):
        with st.popover(ws.book.name, key="book", on_change="rerun"):
            title("Switch portfolio")
            pick = st.selectbox(
                "Demo book",
                list(PRESETS),
                index=list(PRESETS).index(ws.book.name) if ws.book.name in PRESETS else 0,
            )
            note(PRESETS[pick])
            note("Loading a demo replaces current positions in this session.")
            if st.button("Load demo", type="primary", key="demo-load", on_click=_close_demos):
                try:
                    demo = preset(pick, ws.market)
                except (ValueError, ArithmeticError) as exc:
                    st.session_state["demo_issue"] = (
                        f"Cannot load this book. {exc} Check the active market."
                    )
                else:
                    update(ws, book=demo, message=f"{pick} loaded")
        st.html(
            f'<div class="x-context"><span class="desksize">{len(r.trades)} trade{"s" if len(r.trades) != 1 else ""} · {len(r.names)} name{"s" if len(r.names) != 1 else ""}</span>'
            f"<span>{stamp(ws.market.as_of)}</span><span>USD</span>"
            f"<span>{escape(ws.market.source)}</span></div>"
        )
        with st.container(
            key="actions", horizontal=True, vertical_alignment="center", width="content"
        ):
            st.html(
                f'<div class="x-status"><i></i><b>Ready</b><em>{ws.settings.paths:,} paths</em></div>',
                width="content",
            )
            if st.button(
                "Settings",
                icon=":material/tune:",
                key="settings",
                type="tertiary",
                help="Simulation settings",
            ):
                simulation_settings(ws)
            if st.button("Run simulation", icon=":material/play_arrow:", key="run", type="primary"):
                update(ws, message="Simulation complete")
            if st.button(
                "Export", icon=":material/download:", key="export", help="Export valuation"
            ):
                from xva_app.exports import exports

                exports(ws)
    if "demo_issue" in st.session_state:
        note(st.session_state.pop("demo_issue"), "warn")
    if "notice" in st.session_state:
        st.toast(st.session_state.pop("notice"), icon=":material/check:")
    if ws.restricted:
        note("Private session. Public report exports are disabled for imported data.", "warn")
    return str(page)
