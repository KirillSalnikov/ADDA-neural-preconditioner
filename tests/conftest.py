from pathlib import Path

import pytest

from npw.case import Case, kernel
from npw.predict import Particle, Predictor


@pytest.fixture(scope="session")
def prism():
    case = Case("prism", (6, 1), 16, 3, 30)
    return Particle(case, kernel(case))


@pytest.fixture(scope="session")
def net():
    with Predictor() as model:
        yield model


@pytest.fixture(scope="session")
def example():
    return Path(__file__).resolve().parents[1] / "results/example.json"
