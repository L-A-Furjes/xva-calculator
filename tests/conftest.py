"""Public tests always use independently generated quotes."""

import pytest

from xva_core.curves import Market, synthetic_market
from xva_core.domain import Book, Settings
from xva_core.engine.results import Result
from xva_core.engine.valuation import value
from xva_core.portfolios import preset


@pytest.fixture(scope="session")
def demo_market() -> Market:
    return synthetic_market()


@pytest.fixture(scope="session")
def cross(demo_market: Market) -> Book:
    return preset("Cross-asset", demo_market)


@pytest.fixture(scope="session")
def fast() -> Settings:
    return Settings(paths=128, steps_per_year=4)


@pytest.fixture(scope="session")
def base_run(cross: Book, demo_market: Market, fast: Settings) -> Result:
    return value(cross, demo_market, fast)
