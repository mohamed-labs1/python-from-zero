"""Your tests. Run them from projects/p10 with:  uv run pytest

This first one is an example to copy. Write at least five more of your own.
"""

import pytest
from fastapi.testclient import TestClient

from shortener.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    with TestClient(app, follow_redirects=False) as c:
        yield c


def test_the_docs_page_loads(client):
    assert client.get("/docs").status_code == 200
