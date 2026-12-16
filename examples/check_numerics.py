"""Quantify sampling error separately from sensitivity to time-grid refinement."""

from __future__ import annotations

import argparse

import numpy as np

from xva_core.curves import synthetic_market
from xva_core.diagnostics import convergence
from xva_core.domain import Settings
from xva_core.engine.results import estimate
from xva_core.engine.valuation import value
from xva_core.portfolios import preset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=2048, help="Paths per independent run")
    parser.add_argument("--runs", type=int, default=8, help="Replicates per time grid")
    parser.add_argument("--nested", type=int, default=16384, help="Paths for nested prefixes")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("Use two or more independent runs per grid.")
    m = synthetic_market()
    book = preset("Cross-asset", m)
    r = value(book, m, Settings(paths=args.nested))
    print("Nested path prefixes at 12 intervals per year, USD, seed 1729")
    print("Paths       xVA       SE   95% lower   95% upper")
    for e in convergence(r):
        print(f"{2 * e.pairs:5} {e.mean:10.2f} {e.se:8.2f} {e.lower:11.2f} {e.upper:11.2f}")

    # Independent seeds across grids. Changed dates alter the coupling of Brownian draws.
    print(f"\n{args.runs} runs of {args.paths} paths per grid, unpaired across grids, USD")
    print("Steps  Dates       xVA      SE   Replicate SE        CVA     SE    Avg EPE")
    for steps in (4, 12, 24, 52):
        costs, exposures, means = [], [], []
        for i in range(args.runs):
            settings = Settings(paths=args.paths, steps_per_year=steps, seed=10_000 * steps + i)
            run = value(book, m, settings)
            costs.append(run.pair_costs)
            exposures.append(run.profile.average)
            means.append(run.xva.total)
        pairs = np.concatenate(costs, axis=1)
        total, credit = estimate(pairs.sum(axis=0)), estimate(pairs[0])
        replication_se = np.std(means, ddof=1) / np.sqrt(args.runs)
        print(
            f"{steps:5} {len(run.grid.times):6} {total.mean:10.2f} {total.se:7.2f} "
            f"{replication_se:14.2f} {credit.mean:10.2f} {credit.se:6.2f} "
            f"{np.mean(exposures):10.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
