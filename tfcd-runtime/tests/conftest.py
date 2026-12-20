from __future__ import annotations

import numpy as np
import pytest

from tfcd.artifacts import DATA, SOURCES, digest, programs
from tfcd.certificates import Graph


@pytest.fixture(scope="session")
def packed():
    programs()
    src = DATA / "models.bin"
    assert digest(src) == SOURCES[src.name]
    return np.fromfile(src, "<f8").reshape(20, 1346)[0]


@pytest.fixture(scope="session")
def graph(packed):
    return Graph(
        packed[:256].reshape(4, 64).T,
        packed[256:384].reshape(2, 64),
        packed[384:512].reshape(2, 64).T,
        packed[514:578],
        packed[512:514],
    )


@pytest.fixture(scope="session")
def signals():
    return np.fromfile(DATA / "inputs.bin", "<f8")[:2720].reshape(680, 4)
