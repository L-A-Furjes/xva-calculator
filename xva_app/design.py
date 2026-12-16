"""Presentation primitives. User-provided text is escaped at the HTML boundary."""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from html import escape
from pathlib import Path

import streamlit as st

from xva_core.domain import Trade

ASSETS = Path(__file__).with_name("assets")
MARK = b64encode((ASSETS / "mark.svg").read_bytes()).decode()
GITHUB = "https://github.com/L-A-Furjes/xva-calculator"


@dataclass(frozen=True)
class Palette:
    bg: str
    paper: str
    raised: str
    line: str
    grid: str
    text: str
    muted: str
    teal: str
    blue: str
    soft: str
    good: str
    bad: str
    gold: str


DARK = Palette(
    "#090E14",
    "#101822",
    "#16222E",
    "#263342",
    "#1E2A37",
    "#E7EFF7",
    "#99AABE",
    "#48CFBB",
    "#76ADFA",
    "#AEC6E9",
    "#59D5A2",
    "#F48A84",
    "#EABE73",
)
LIGHT = Palette(
    "#F3F6F9",
    "#FFFFFF",
    "#E9F0F6",
    "#CFD9E1",
    "#E1E8EF",
    "#142332",
    "#526779",
    "#007568",
    "#2B64B0",
    "#626399",
    "#08754A",
    "#AB383B",
    "#8B5814",
)


def palette() -> Palette:
    return LIGHT if st.context.theme.type == "light" else DARK


def inject() -> None:
    p = palette()
    tokens = "".join(f"--x-{k}:{v};" for k, v in vars(p).items())
    st.html("<style>:root{" + tokens + "}</style>")
    st.html(ASSETS / "desk.css")


def usd(n: float, *, signed: bool = False, full: bool = False, places: int = 2) -> str:
    """Readable on a compact blotter. Keep reconciliations to whole dollars or cents."""
    if abs(n) < 0.5:
        return "$0"
    prefix = "−" if n < 0 else "+" if signed else ""
    a = abs(n)
    if not full:
        for scale, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
            if a >= scale:
                return f"{prefix}${a / scale:,.{places}f}{unit}"
    return f"{prefix}${a:,.0f}"


def fmt(n: float, spec: str) -> str:
    """Format a number with the same minus sign as the USD amounts."""
    return format(n, spec).replace("-", "−")


def signed(n: float) -> str:
    return "positive" if n >= 0.5 else "negative" if n <= -0.5 else ""


def pct(n: float, places: int = 2) -> str:
    return fmt(n, f".{places}%")


def quote(n: float, product: str) -> str:
    """Strike of a trade, as a coupon or as USD per EUR."""
    return f"{n:.5f}" if product == "FX" else pct(n, 4)


def offer(n: float, product: str) -> str:
    """Price of a ticket. A swaption quotes its premium in bp of notional."""
    return f"{n * 1e4:,.2f} bp" if product == "SWPT" else quote(n, product)


def tenor(years: float) -> str:
    if years == 0:
        return "Today"
    if abs(years - round(years)) < 1e-8:
        return f"{years:.0f}Y"
    if years < 2 and abs(years * 12 - round(years * 12)) < 1e-7:
        return f"{years * 12:.0f}M"
    if years < 1 and abs(years * 365 - round(years * 365)) < 1e-7:
        days = round(years * 365)
        return f"{days // 7}W" if days % 7 == 0 else f"{days}D"
    if 0 < years < 1 / 12:
        return f"{years * 365:.2f}".rstrip("0").rstrip(".") + "D"
    return f"{years:.2f}".rstrip("0").rstrip(".") + "Y"


def life(t: Trade) -> str:
    """Time to maturity, or expiry into swap tenor as a swaption is quoted."""
    if t.product == "SWPT":
        return f"{tenor(t.start)} × {tenor(t.maturity - t.start)}"
    return tenor(t.maturity)


def horizon(years: float) -> str:
    """Name a simulation date as a desk would, such as 1Y 6M or the eve of a payment."""
    if not years:
        return "today"
    months = round(years * 12)
    if months and abs(years * 12 - months) < 1e-6:
        y, m = divmod(months, 12)
        return " ".join(x for x in (f"{y}Y" if y else "", f"{m}M" if m else "") if x)
    if months and abs(months / 12 - years - 1 / 250) < 1e-9:
        return horizon(months / 12) + " − 1d"
    return f"{years:.2f}Y"


def stamp(iso: str) -> str:
    return date.fromisoformat(iso).strftime("%d %b %Y")


def ratio(delta: float, base: float) -> str:
    return f"{100 * delta / base:.1f}%" if abs(base) > 1e-8 else "n.a."


def head(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    st.html(
        f'<div class="x-head"><span class="overline">{escape(eyebrow)}</span>'
        f"<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>"
    )


def title(name: str, caption: str = "", tag: str = "") -> None:
    st.html(
        f'<div class="x-title"><div><h2>{escape(name)}</h2><p>{escape(caption)}</p></div>'
        f'<span class="x-tag">{escape(tag)}</span></div>'
    )


def note(text: str, kind: str = "") -> None:
    st.html(f'<div class="x-note {kind}">{escape(text)}</div>')


def brand() -> None:
    st.html(
        f'<div class="x-brand"><img alt="" width="34" height="31" src="data:image/svg+xml;base64,{MARK}"><b>xVA</b><span>Counterparty Risk<br>&amp; Pricing</span></div>',
        width="content",
    )


@dataclass(frozen=True)
class Metric:
    name: str
    value: str
    detail: str = ""
    tone: str = ""


def metric_text(value: str) -> str:
    """Abbreviate very large whole-dollar amounts while keeping the full tooltip."""
    sign, _, digits = value.partition("$")
    if len(value) > 12 and sign in {"", "−", "+"} and digits.replace(",", "").isdecimal():
        amount = float(digits.replace(",", ""))
        return sign + usd(amount)
    return value


def stats(*items: Metric, hero: bool = False, key: str = "") -> None:
    parts = "".join(
        f'<div class="x-stat"><label>{escape(i.name)}</label>'
        f'<strong class="{i.tone}" title="{escape(i.value)}">{escape(metric_text(i.value))}</strong>'
        f"<small>{escape(i.detail)}</small></div>"
        for i in items
    )
    st.html(
        f'<div class="x-grid"><div class="x-stats n{len(items)} {"hero" if hero else ""} {key}" style="--count:{len(items)}">{parts}</div></div>'
    )


class Markup(str):
    """Only internal components may construct trusted markup."""


def cell(value: str, tone: str = "", secondary: str = "") -> Markup:
    return Markup(
        f'<span class="{tone}">{escape(value)}</span>'
        + (f"<small>{escape(secondary)}</small>" if secondary else "")
    )


def money(value: float, signed_value: bool = True, full: bool = True) -> Markup:
    return cell(usd(value, signed=signed_value, full=full), signed(value) if signed_value else "")


def bar(fraction: float) -> Markup:
    bounded = min(100, max(0, 100 * fraction))
    return Markup(
        f'<div class="x-bar"><i><b style="width:{bounded:.3f}%"></b></i><span>{fraction:.1%}</span></div>'
    )


def table(
    headers: Sequence[str],
    rows: Iterable[Sequence[object]],
    *,
    left: tuple[int, ...] = (0,),
    total: bool = False,
    detail: bool = False,
    height: int = 0,
) -> None:
    def row(values: Sequence[object], tag: str) -> str:
        items = []
        for i, v in enumerate(values):
            txt = v if isinstance(v, Markup) else escape(str(v))
            cls = "label" if i in left else "num"
            items.append(f'<{tag} class="{cls}">{txt}</{tag}>')
        return "<tr>" + "".join(items) + "</tr>"

    body = "".join(row(r, "td") for r in rows)
    limits = f"max-height:{height}px;" if height else ""
    classes = "x-table" + (" totals" if total else "") + (" detailed" if detail else "")
    st.html(
        f'<div class="x-scroll" tabindex="0" style="{limits}"><table class="{classes}"><thead>'
        f"{row(headers, 'th')}</thead><tbody>{body}</tbody></table></div>"
    )


def footer() -> None:
    st.html(
        '<footer class="x-footer"><span>Lucas-Aleksander Fürjes &nbsp; / &nbsp; Independent personal project</span>'
        f'<a href="{GITHUB}" target="_blank" rel="noopener noreferrer">GitHub ↗</a></footer>'
    )


def sections(name: str, subtitle: str, choices: Sequence[str], key: str) -> str:
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        head(name, subtitle)
        active = st.pills(
            name + " section",
            list(choices),
            default=choices[0],
            required=True,
            label_visibility="collapsed",
            key="section-" + key,
            wrap=True,
        )
    return str(active)


def amount_change(n: float, *, risk: bool = False) -> Markup:
    """Show the sign of the change and colour its effect on the bank.

    A larger exposure or EAD is bad news, so risk=True swaps the two colours.
    Sub-dollar shocks keep their cents.
    """
    if abs(n) < 0.005:
        return cell("$0")
    prefix = "+" if n > 0 else "−"
    v = f"{prefix}$" + (f"{abs(n):,.2f}" if abs(n) < 100 else f"{abs(n):,.0f}")
    return cell(v, "positive" if (n > 0) != risk else "negative")
