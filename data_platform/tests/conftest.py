import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def spark():
    import spark as spark_session

    s = spark_session.session("tests")
    yield s
    s.stop()
