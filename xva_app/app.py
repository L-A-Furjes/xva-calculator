"""Run with streamlit run xva_app/app.py."""

import sys
from pathlib import Path

import streamlit as st

# The CLI adds the script directory to the import path. Put its parent there
# too so both packages follow the checkout when an installed wheel is older.
if (checkout := str(Path(__file__).resolve().parents[1])) not in sys.path:
    sys.path.insert(0, checkout)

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
