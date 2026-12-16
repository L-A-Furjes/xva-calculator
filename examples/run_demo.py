"""Run a reproducible synthetic price, with optional reports and input templates."""

from __future__ import annotations

import argparse
from pathlib import Path

from xva_core.curves import custom_template, historical_template, synthetic_market
from xva_core.deal import incremental, solve_quote
from xva_core.domain import Settings
from xva_core.engine.valuation import value
from xva_core.portfolios import PRESETS, candidate, preset
from xva_core.risk import sensitivities, stress_suite
from xva_core.storage import portfolio_csv, profile_csv, scenario_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", choices=tuple(PRESETS), default="Cross-asset")
    parser.add_argument("--paths", type=int, default=2048, help="Even Monte Carlo path count")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--steps", type=int, default=12, help="Regular intervals per year, before events"
    )
    parser.add_argument(
        "--out", type=Path, help="Generate reports and synthetic input templates here"
    )
    parser.add_argument(
        "--solve", action="store_true", help="Reprice the proposed coupon to break-even"
    )
    parser.add_argument(
        "--fit-fx", action="store_true", help="Fit the FX diffusion to all ATM variances"
    )
    args = parser.parse_args()
    settings = Settings(
        paths=args.paths, seed=args.seed, steps_per_year=args.steps, fit_fx=args.fit_fx
    )
    market = synthetic_market()
    book = preset(args.portfolio, market)
    r = value(book, market, settings)
    d = incremental(book, candidate(book, market, settings), market, settings)
    print(f"{book.name} | {market.as_of} | {market.source} | {r.run_id}")
    print(f"USD, bank side | {settings.paths:,} paths | seed {settings.seed}")
    for label, amount in [
        ("Clean", r.clean),
        *r.xva.items().items(),
        ("Total xVA", r.xva.total),
        ("Adjusted", r.adjusted),
        ("Peak PFE 95%", r.profile.peak),
        ("EAD", r.ead),
        ("Standalone xVA", d.standalone.xva.total),
        ("Incremental xVA", d.delta.total),
    ]:
        print(f"{label:21} {amount:>16,.2f}")
    print(f"Paired incremental SE {d.uncertainty.se:16,.2f}")
    print(f"Fair {d.fair:.6%} | Indication {d.quote:.6%} | Shift {d.shift:+.3f} bp")
    if args.solve:
        s = solve_quote(d)
        print(f"Repriced coupon {s.quote:.7%} | Residual USD {s.residual:+.4f}")
    if args.out:
        from xva_core.reporting import excel_report, pdf_report

        risks = stress_suite(r)
        greeks = sensitivities(r)
        folder = args.out
        files = {
            "portfolio.csv": portfolio_csv(book),
            "exposure.csv": profile_csv(r),
            "scenario.json": scenario_json(book, settings, market),
            "market-example.csv": custom_template(),
            "xVA_Report.pdf": pdf_report(r, d, risks, greeks),
            "xVA_Analysis.xlsx": excel_report(r, d, risks, greeks),
        }
        for currency, data in zip(("USD", "EUR", "FX"), historical_template(), strict=True):
            files[f"history-{currency}.csv"] = data
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (folder / name).write_bytes(data)
        print(f"Wrote {len(files)} synthetic outputs to {folder}")


if __name__ == "__main__":
    main()
