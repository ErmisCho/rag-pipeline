import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spark as spark_session  # noqa: E402


@pytest.fixture(scope="session")
def spark():
    s = spark_session.session("tests")
    yield s
    s.stop()
