"""Wall-clock measurements including model setup, revaluation and risk suites."""

from __future__ import annotations

import argparse
import platform
from collections.abc import Callable
from statistics import median
from time import perf_counter

import numpy as np
import scipy

from xva_core.curves import synthetic_market
from xva_core.deal import incremental
from xva_core.domain import Settings
from xva_core.engine.valuation import value
from xva_core.portfolios import candidate, preset
from xva_core.risk import Shock, impact, sensitivities, stress_suite


def measure(label: str, task: Callable[[], object], reps: int) -> None:
    elapsed = []
    for _ in range(reps):
        begin = perf_counter()
        task()
        elapsed.append(perf_counter() - begin)
    print(
        f"{label:25} {median(elapsed):8.4f} s  [{min(elapsed):.4f}, {max(elapsed):.4f}]", flush=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--paths", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--full", action="store_true", help="Time stresses and sensitivities too")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Use a positive repeat count.")

    def rebuild() -> None:
        synthetic_market.cache_clear()
        synthetic_market()

    print(
        platform.system(),
        platform.machine(),
        platform.python_version(),
        "numpy",
        np.__version__,
        "scipy",
        scipy.__version__,
    )
    print("Elapsed seconds, median and range from", args.repeat, "repetitions after imports")
    measure("Synthetic market", rebuild, args.repeat)
    m = synthetic_market()
    b = preset("Cross-asset", m)
    s = Settings(paths=args.paths, steps_per_year=args.steps)
    trade = candidate(b, m, s)
    r = value(b, m, s)
    print(f"Paths {s.paths} | dates {len(r.grid.times)} | batches {r.batches} | {r.run_id}")
    print(f"Total xVA {r.xva.total:.2f} | SE {r.uncertainty.se:.2f} | CVA {r.xva.cva:.2f}")
    measure("Portfolio", lambda: value(b, m, s), args.repeat)
    measure("Pre-trade, three books", lambda: incremental(b, trade, m, s), args.repeat)
    measure("Client CS01", lambda: impact(r, Shock("CDS", "1 bp", cp_bp=1)), args.repeat)
    if args.full:
        measure("11 stresses", lambda: stress_suite(r), args.repeat)
        measure("12 sensitivities", lambda: sensitivities(r), args.repeat)


if __name__ == "__main__":
    main()
