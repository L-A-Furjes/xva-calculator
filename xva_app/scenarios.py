"""Session-only scenario cache shared between visual analytics and downloads."""

import streamlit as st

from xva_app.state import Workspace
from xva_core.risk import GREEKS, STRESSES, Impact, Shock, bucket_shocks, impact


def scenarios(ws: Workspace, family: str) -> tuple[Impact, ...]:
    shocks: tuple[Shock, ...]
    if family in ws.failures:
        return cached(ws, family)
    if family == "Stresses":
        shocks = STRESSES
    elif family == "Sensitivities":
        shocks = GREEKS
    else:
        shocks = bucket_shocks(
            ws.market,
            credit=family.endswith("CDS"),
            currency="EUR" if family == "EUR OIS" else "USD",
            bank=family == "Bank CDS",
        )
    values = []
    errors = []
    progress = st.progress(0.0, text="Preparing common scenarios…")
    try:
        for i, shock in enumerate(shocks):
            progress.progress(
                i / len(shocks), text=f"{family} · {i + 1} of {len(shocks)} · {shock.name}"
            )
            try:
                values.append(impact(ws.result, shock))
            except (ValueError, ArithmeticError) as exc:
                errors.append(f"{shock.name} could not be priced. {exc}")
    finally:
        progress.empty()
    # The presence of a key records a completed attempt, even if all shocks failed.
    ws.failures[family] = tuple(errors)
    if family == "Stresses":
        ws.stresses = tuple(values)
    elif family == "Sensitivities":
        ws.sensitivities = tuple(values)
    else:
        ws.buckets[family] = tuple(values)
    return tuple(values)


def cached(ws: Workspace, family: str) -> tuple[Impact, ...]:
    if family == "Stresses":
        return ws.stresses
    if family == "Sensitivities":
        return ws.sensitivities
    return ws.buckets.get(family, ())
