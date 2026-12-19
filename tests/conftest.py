import pytest
from pathlib import Path


@pytest.fixture
def datafile():
    return Path("/data/librilight_100h.jsonl") # this path stems from Modal Volume `libri-light`