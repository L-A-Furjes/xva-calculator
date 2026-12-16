"""Revalue three books with the separate code of examples/cross_check.py on every run."""

import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "cross_check.py"


@pytest.mark.parametrize("book", ["Cross-asset", "Daily margin", "Rate options"])
def test_separate_code_reaches_the_same_charges(book: str) -> None:
    rows = runpy.run_path(str(SCRIPT))["compare"](book, 512)
    assert [row[0] for row in rows] == ["CVA", "DVA", "FVA"]
    for charge, engine, second, distance in rows:
        assert abs(distance) < 4, (charge, engine, second)
        # Without a difference in sampling the distance would not mean much.
        assert engine != second and engine * second > 0
