"""Run with streamlit run xva_app/app.py."""

import sys
from pathlib import Path
from threading import Lock

import streamlit as st

# The CLI adds the script directory to the import path. Put its parent there
# too so both packages follow the checkout when an installed wheel is older.
CHECKOUT = Path(__file__).resolve().parents[1]
if str(CHECKOUT) not in sys.path:
    sys.path.insert(0, str(CHECKOUT))


@st.cache_resource(show_spinner=False)
def import_lock() -> Lock:
    """One lock per process, so two sessions never reload the packages together."""
    return Lock()


def drop_outdated_modules() -> None:
    """Forget modules and cached results that are older than the files on disk.

    A hosted update replaces the files under a running process. Streamlit then
    reloads the interface only if a session is open, and never the engine.
    """
    packages = ("xva_app", "xva_core")
    loaded = [name for name in list(sys.modules) if name.split(".")[0] in packages]
    loaded_at = getattr(sys.modules.get("xva_core"), "LOADED_AT", 0)
    files = (path for name in packages for path in (CHECKOUT / name).rglob("*.py"))
    if loaded and max(path.stat().st_mtime_ns for path in files) > loaded_at:
        for name in loaded:
            sys.modules.pop(name, None)
        st.cache_data.clear()


with import_lock():
    drop_outdated_modules()
    from xva_app.design import ASSETS, footer, inject
    from xva_app.shell import shell
    from xva_app.state import current
    from xva_app.tour import guide, invitation
    from xva_app.views.analytics import analytics
    from xva_app.views.capital import capital
    from xva_app.views.dealing import dealing
    from xva_app.views.exposures import exposures
    from xva_app.views.markets import markets
    from xva_app.views.methods import methods
    from xva_app.views.overview import overview
    from xva_app.views.portfolio import portfolio
    from xva_app.views.risks import risks


def main() -> None:
    st.set_page_config(
        page_title="xVA · Counterparty Risk & Pricing",
        page_icon=str(ASSETS / "mark.svg"),
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject()
    ws = current()
    page = shell(ws)
    if page != "Deal pricing" and ws.ticket_error:
        # Preserve incomplete controls during navigation. Streamlit normally
        # discards widgets that were not rendered during the current run.
        prefix = f"ticket-{ws.ticket_revision}-"
        for key in list(st.session_state):
            if isinstance(key, str) and key.startswith(prefix):
                st.session_state[key] = st.session_state[key]
    # The ticket can change below, so describe it once the page is complete.
    active = st.session_state.get("tour") is not None
    above = st.container(key="tour-slot") if active else None
    if page == "Overview":
        if above is None:
            invitation(ws)
        overview(ws)
    elif page == "Methods":
        methods(ws)
    elif page == "Market data":
        markets(ws)
    elif page == "SA-CCR":
        capital(ws)
    elif page == "Risk & stress":
        risks(ws)
    elif page == "xVA":
        analytics(ws)
    elif page == "Exposure":
        exposures(ws)
    elif page == "Portfolio":
        portfolio(ws)
    elif page == "Deal pricing":
        dealing(ws)
    if above is not None:
        with above:
            guide(ws, page)
    footer()


if __name__ == "__main__":
    main()
