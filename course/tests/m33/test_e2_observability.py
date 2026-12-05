import json
import logging
import re
import uuid

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from pfz.testing import load

ex = load("m33.e2_observability")


class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []
        self.setFormatter(ex.JsonFormatter())

    def emit(self, record):
        self.lines.append(self.format(record))

    def records(self):
        return [json.loads(line) for line in self.lines]


@pytest.fixture
def logger():
    log = logging.getLogger(f"pfz-test-{uuid.uuid4().hex}")
    log.setLevel(logging.INFO)
    log.propagate = False
    log.addHandler(ListHandler())
    return log


def logged(logger):
    return logger.handlers[0].records()


@pytest.fixture
def api(logger):
    app = FastAPI()

    @app.get("/hello")
    def hello():
        return {"hello": "world"}

    @app.get("/items/{n}")
    def item(n: int):
        raise HTTPException(status_code=404, detail="no such item")

    @app.get("/boom")
    def boom():
        return {"x": 1 / 0}

    ex.add_observability(app, logger)
    return TestClient(app)


def test_the_formatter_writes_one_line_of_json(logger):
    logger.info("hello %s", "world", extra={"path": "/x", "status": 200})
    line = logger.handlers[0].lines[0]
    assert "\n" not in line
    data = json.loads(line)
    assert data["message"] == "hello world" and data["level"] == "INFO"
    assert data["logger"] == logger.name
    assert data["path"] == "/x" and data["status"] == 200
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", data["time"]), data["time"]


def test_the_formatter_leaves_out_fields_that_are_not_there(logger):
    logger.warning("careful")
    assert set(logged(logger)[0]) == {"time", "level", "logger", "message"}


def test_the_formatter_records_exceptions(logger):
    try:
        1 / 0  # noqa: B018  (we want the exception)
    except ZeroDivisionError:
        logger.exception("it broke")
    data = logged(logger)[0]
    assert data["level"] == "ERROR" and data["error"] == "ZeroDivisionError: division by zero"


def test_each_response_gets_a_new_request_id(api):
    a = api.get("/hello").headers.get("x-request-id", "")
    b = api.get("/hello").headers.get("x-request-id", "")
    assert re.fullmatch(r"[0-9a-f]{32}", a), f"expected a uuid4 hex ID, got {a!r}"
    assert a != b


def test_a_good_incoming_request_id_is_kept(api):
    r = api.get("/hello", headers={"X-Request-ID": "checkout-1234-abcd"})
    assert r.headers["x-request-id"] == "checkout-1234-abcd"


@pytest.mark.parametrize(
    "bad", ["short", "has spaces in it", "<script>alert(1)</script>", "x" * 65]
)
def test_a_bad_incoming_request_id_is_replaced(api, bad):
    r = api.get("/hello", headers={"X-Request-ID": bad})
    assert re.fullmatch(r"[0-9a-f]{32}", r.headers["x-request-id"])


def test_one_log_line_per_request(api, logger):
    r = api.get("/hello")
    [rec] = logged(logger)
    assert rec["message"] == "request" and rec["level"] == "INFO"
    assert rec["method"] == "GET" and rec["path"] == "/hello" and rec["status"] == 200
    assert rec["request_id"] == r.headers["x-request-id"]
    assert isinstance(rec["duration_ms"], float) and rec["duration_ms"] >= 0


def test_error_statuses_are_logged(api, logger):
    assert api.get("/items/7").status_code == 404
    assert logged(logger)[0]["status"] == 404


def test_a_crash_becomes_a_500_with_the_request_id(api, logger):
    r = api.get("/boom")
    assert r.status_code == 500
    body = r.json()
    assert body["detail"] == "Internal Server Error"
    assert body["request_id"] == r.headers["x-request-id"]
    [rec] = logged(logger)
    assert rec["level"] == "ERROR" and rec["status"] == 500
    assert rec["error"].startswith("ZeroDivisionError")
