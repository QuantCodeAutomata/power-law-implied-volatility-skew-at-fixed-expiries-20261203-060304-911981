"""Shared pytest fixtures.

No experiment in this repository uses live market data (the paper's
experiments are simulation studies of stochastic volatility models), so no
``market_data`` fixture is needed; the marker is still registered for
consistency with the project-wide testing conventions.
"""

import numpy as np
import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: requires a live market-data API key")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)
