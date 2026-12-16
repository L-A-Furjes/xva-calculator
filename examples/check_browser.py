"""Exercise the synthetic app in Chromium. Optionally save the five viewport sizes."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PAGES = (
    ("Overview", "overview-bridge"),
    ("Portfolio", "blotter"),
    ("Deal pricing", "deal-breakdown"),
    ("Exposure", "offset"),
    ("xVA", "cost-attribution"),
    ("Risk & stress", "impact"),
    ("Market data", "pillar-data"),
    ("SA-CCR", "ead-aggregate"),
    ("Methods", "method-ticket"),
)
SIZES = ((1440, 900), (1920, 1080), (1280, 800), (820, 1180), (390, 844))

# Community Cloud shows the app in a frame and asks it for a toolbar over the page.
HOST = "https://preview.streamlit.app/"
HOST_PAGE = """<!doctype html><meta name="viewport" content="width=device-width">
<style>body { margin: 0 } iframe { border: 0; display: block; width: 100vw; height: 100vh }</style>
<iframe src="APP"></iframe>
<script>addEventListener("message", event => {
  if (event.data.type === "GUEST_READY") event.source.postMessage(
    { stCommVersion: 1, type: "SET_TOOLBAR_ITEMS", items: [{ key: "fork", label: "Fork" }] }, "*");
})</script>"""


@contextmanager
def local_server(*, allow_files: bool = False) -> Iterator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/"
    env = {k: v for k, v in os.environ.items() if not k.startswith("XVA_")}
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    if allow_files:
        env["XVA_LOCAL_MARKET"] = "1"
    server = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-m",
            "streamlit",
            "run",
            "xva_app/app.py",
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--server.headless=true",
            "--server.fileWatcherType=none",
        ],
        env=env,
        cwd=ROOT,
    )
    try:
        until = time.monotonic() + 30
        while server.poll() is None and time.monotonic() < until:
            try:
                with urlopen(url + "_stcore/health", timeout=1) as response:
                    ok = response.status == 200
            except OSError:
                ok = False
            if ok:
                yield url
                return
            time.sleep(0.2)
        raise RuntimeError("The test server did not start.")
    finally:
        server.terminate()
        server.wait(timeout=15)


def inspect(page: Page, folder: Path | None) -> None:
    for index, (name, panel) in enumerate(PAGES):
        page.set_viewport_size({"width": 1440, "height": 900})
        if index:
            page.locator(".st-key-view").get_by_text(name, exact=True).click()
        page.locator(f".st-key-panel-{panel}").first.wait_for()
        page.locator('[data-testid="stApp"][data-test-script-state="notRunning"]').wait_for()
        page.locator(".x-footer").wait_for()
        page.evaluate("document.fonts.ready")
        page.mouse.move(2, 2)
        if page.locator('[data-testid="stException"]').count():
            raise AssertionError(f"Streamlit error on {name}")
        for w, h in SIZES:
            page.set_viewport_size({"width": w, "height": h})
            main = page.locator('[data-testid="stMain"]')
            main.evaluate("e => e.scrollTo(0,0)")
            # Allow the responsive Plotly charts to be resized before measurement.
            page.wait_for_timeout(500 if folder else 320)
            overflow = main.evaluate("e => e.scrollWidth - window.innerWidth")
            if overflow > 1:
                raise AssertionError(f"{name} overflows by {overflow}px at {w} × {h}")
            if folder:
                folder.mkdir(parents=True, exist_ok=True)
                page.screenshot(
                    path=folder / f"{index + 1:02}-{panel}-{w}.png", animations="disabled"
                )
        print(f"{name} checked at {len(SIZES)} viewport sizes", flush=True)


def check_touch(page: Page) -> None:
    """Check that the persistent touch toolbar leaves chart values visible."""
    page.locator(".x-footer").wait_for()
    page.evaluate("document.fonts.ready")
    for panel in ("overview-profile", "overview-bridge"):
        chart = page.locator(f".st-key-panel-{panel} .js-plotly-plot").first
        chart.locator(".modebar-btn").first.wait_for()
        chart.scroll_into_view_if_needed()
        clear = chart.evaluate(
            """plot => {
                const frame = plot.closest(".stElementContainer");
                const region = frame.getBoundingClientRect();
                const tools = plot.querySelector(".modebar").getBoundingClientRect();
                const canvas = plot.getBoundingClientRect();
                return tools.top >= region.top - 1 && tools.bottom <= canvas.top + 1
                    && canvas.bottom <= region.bottom + 1 && frame.scrollWidth <= frame.clientWidth + 1;
            }"""
        )
        if not clear:
            raise AssertionError(f"Clipped plot or overlapping touch controls in {panel}")
    profile = page.locator(".st-key-panel-overview-profile")
    expand = profile.locator('[data-title="Fullscreen"]')
    expand.tap()
    profile.locator('[data-title="Close fullscreen"]').tap()
    expand.wait_for()
    link = page.locator(".x-footer a")
    link.evaluate("a => a.scrollIntoView({block: 'end', behavior: 'instant'})")
    page.locator('[data-testid="stMain"]').evaluate("m => m.scrollTop = m.scrollHeight")
    if link.evaluate("a => innerHeight - a.getBoundingClientRect().bottom") < 48:
        raise AssertionError("Project link too close to the hosted app controls")
    print("Touch chart controls, fullscreen and footer checked.", flush=True)


def check_tour(page: Page, url: str) -> None:
    """Follow the guide as a visitor to the hosted app sees it."""
    page.emulate_media(reduced_motion="reduce")
    page.route(
        HOST,
        lambda route: route.fulfill(content_type="text/html", body=HOST_PAGE.replace("APP", url)),
    )
    page.goto(HOST)
    app = page.frame_locator("iframe")
    app.get_by_text("Fork", exact=True).wait_for()
    app.locator(".st-key-tour-start button").click()
    guide = app.locator(".st-key-tour")
    for step in range(1, 6):
        guide.locator("small", has_text=f"{step} / 5").wait_for()
        page.wait_for_timeout(900)
        visible = guide.evaluate(
            """guide => {
                const box = e => e.getBoundingClientRect();
                const panel = [...document.querySelectorAll('[class*="st-key-panel-"]')]
                    .find(e => getComputedStyle(e).outlineStyle === "solid");
                return box(guide).top >= box(document.querySelector("header")).bottom
                    && box(panel).top >= box(guide).bottom
                    && innerHeight - box(panel).top >= Math.min(box(panel).height, 200);
            }"""
        )
        if not visible:
            raise AssertionError(f"Guide step {step} hides its text or its panel")
        guide.locator(".st-key-tour-next button, .st-key-tour-finish button").click()
    guide.wait_for(state="hidden")
    assert not app.locator('[data-testid="stException"]').count()
    size = page.viewport_size or {}
    print(
        f"Guide followed under the hosting toolbar at {size['width']} × {size['height']}",
        flush=True,
    )


def exercise(page: Page) -> bytes:
    """Download a synthetic valuation, book the proposed trade and restore the book."""
    from io import BytesIO
    from math import isclose

    from openpyxl import load_workbook

    from xva_core.curves import synthetic_market
    from xva_core.deal import incremental, solve_quote
    from xva_core.domain import Settings
    from xva_core.portfolios import candidate, preset
    from xva_core.storage import import_book, load_scenario, portfolio_csv, profile_csv

    def go(name: str) -> None:
        page.locator(".st-key-view").get_by_text(name, exact=True).click()
        panel = dict(PAGES)[name]
        page.locator(f".st-key-panel-{panel}").first.wait_for()

    def download(label: str) -> bytes:
        with page.expect_download() as waiting:
            page.get_by_text(label, exact=True).first.click()
        content = waiting.value.path().read_bytes()
        waiting.value.delete()
        return content

    market = synthetic_market()
    book = preset("Cross-asset", market)
    settings = Settings()
    deal = incremental(book, candidate(book, market, settings), market, settings)
    base = deal.before
    page.set_viewport_size({"width": 1440, "height": 900})
    go("Overview")
    assert f"{abs(base.xva.total):,.0f}" in page.locator(".x-stats").first.inner_text()
    page.locator(".st-key-export").get_by_role("button", name="Export", exact=True).click()
    page.get_by_text("Prepare PDF and Excel", exact=True).click()
    page.get_by_text("Download PDF", exact=True).first.wait_for()
    assert download("Download PDF").startswith(b"%PDF-")
    sheet = download("Download Excel")
    positions = download("Positions CSV")
    replay = download("Scenario JSON")
    assert load_scenario(replay, market) == (book, settings)
    assert positions == portfolio_csv(book)
    assert download("Exposure CSV") == profile_csv(base)
    assert import_book(sheet, "Portfolio", 5).trades == book.trades
    wb = load_workbook(BytesIO(sheet), data_only=True, read_only=True)
    try:
        assert len(wb.worksheets) == 12
        for key, expected in {
            "F6": base.clean,
            "G6": base.xva.total,
            "H6": base.adjusted,
            "I6": base.ead,
            "I14": base.profile.peak,
        }.items():
            assert isclose(wb["Summary"][key].value, expected, rel_tol=1e-10)
    finally:
        wb.close()
    page.keyboard.press("Escape")
    page.locator('[role="dialog"]').wait_for(state="hidden")
    print("All five downloads and workbook valuations checked.", flush=True)

    go("Deal pricing")
    assert f"{deal.delta.total:,.0f}" in page.locator(".st-key-deal-summary").inner_text()
    page.get_by_text("Solve with repricing", exact=True).click()
    page.get_by_text("Use solved strike", exact=True).wait_for()
    assert f"{solve_quote(deal).quote:.4%}" in page.locator(".st-key-panel-deal-quote").inner_text()
    page.locator(".st-key-book-ticket button").first.click()
    page.locator(".desksize").filter(has_text="10 trades").wait_for()
    go("Portfolio")
    assert not page.locator(".st-key-import-positions button").count()
    go("Market data")
    page.get_by_text("Data & import", exact=True).first.click()
    page.get_by_text("Synthetic market only", exact=False).first.wait_for()
    assert not page.locator('input[type="file"]').count()
    page.get_by_text("Reset synthetic demo", exact=True).first.click()
    page.locator(".desksize").filter(has_text="9 trades").wait_for()
    go("Exposure")
    page.get_by_text("Compare CSAs", exact=True).first.click()
    page.get_by_text("Compare agreements", exact=True).first.click()
    page.get_by_text("Apply proposal to book", exact=True).wait_for()
    go("Risk & stress")
    page.get_by_text("Sensitivities", exact=True).first.click()
    page.get_by_text("USD IR01", exact=True).first.wait_for()
    go("Market data")
    page.locator(".st-key-section-market").get_by_text("Model", exact=True).click()
    page.get_by_text("Synthetic history for", exact=False).first.wait_for()
    assert not page.locator('input[type="file"]').count()
    assert not page.locator('[data-testid="stException"]').count()
    print("Quote, booking, reset, CSA, risk and public import gates checked.", flush=True)
    return positions


def restore_local(page: Page, positions: bytes) -> None:
    """Check that the separate local file workflow still restores a synthetic CSV."""
    page.locator(".st-key-view").get_by_text("Deal pricing", exact=True).click()
    page.locator(".st-key-book-ticket button").first.click()
    page.locator(".desksize").filter(has_text="10 trades").wait_for()
    page.locator(".st-key-view").get_by_text("Portfolio", exact=True).click()
    page.locator(".st-key-import-positions button").first.click()
    page.locator('[role="dialog"] input[type="file"]').set_input_files(
        {"name": "positions.csv", "mimeType": "text/csv", "buffer": positions}
    )
    page.get_by_text("Replace portfolio", exact=True).first.click()
    page.locator(".desksize").filter(has_text="9 trades").wait_for()
    assert not page.locator('[data-testid="stException"]').count()
    print("Local CSV restoration checked.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--channel", choices=["chrome", "msedge"], help="Use an installed browser.")
    parser.add_argument(
        "--exercise", action="store_true", help="Exercise reports, booking, import, CSA and risk."
    )
    args = parser.parse_args()
    with local_server() as url, sync_playwright() as pw:
        # The simulated host is a public address, which Chrome keeps away from loopback.
        browser = pw.chromium.launch(
            channel=args.channel, args=["--disable-features=LocalNetworkAccessChecks"]
        )
        errors = []
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900}, locale="en-US")
            origins = [url]

            def restrict_to_local(target: Page) -> None:
                target.route(
                    "**/*",
                    lambda route: (
                        route.continue_()
                        if route.request.url.startswith((*origins, "data:", "blob:"))
                        else route.abort()
                    ),
                )
                target.on("pageerror", lambda error: errors.append(str(error)))
                target.set_default_timeout(60_000)

            restrict_to_local(page)
            page.goto(url)
            page.get_by_text("Synthetic Demo", exact=True).first.wait_for()
            inspect(page, args.screenshots)
            if args.exercise:
                touch = browser.new_page(
                    viewport={"width": 390, "height": 844},
                    is_mobile=True,
                    has_touch=True,
                    locale="en-US",
                )
                restrict_to_local(touch)
                touch.goto(url)
                check_touch(touch)
                check_tour(touch, url)
                touch.close()
                positions = exercise(page)
                check_tour(page, url)
                with local_server(allow_files=True) as private_url:
                    origins.append(private_url)
                    page.goto(private_url)
                    page.get_by_text("Synthetic Demo", exact=True).first.wait_for()
                    restore_local(page, positions)
            if errors:
                raise AssertionError(errors)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
