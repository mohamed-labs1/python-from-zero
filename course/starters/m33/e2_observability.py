"""Exercise m33-e2: Request IDs, timing and JSON logs

When a service misbehaves in production, its logs are all you have. Good logs are
*structured*: one JSON object per line, which tools can search, filter and count. And every
line about one request carries the same *request ID*, so you can follow that request through
everything it touched.

1. Write `JsonFormatter.format(record)`. It returns one line of JSON with the keys `time`
   (UTC with milliseconds, like `"2026-03-14T09:26:53.589Z"`; `record.created` is the time as
   a Unix timestamp), `level` (`record.levelname`), `logger` (`record.name`) and `message`
   (`record.getMessage()`), plus each name in `EXTRA_FIELDS` that the record has.
   `logger.info("request", extra={"path": "/"})` sets `record.path`. If the record carries an
   exception (`record.exc_info` is set), also add `error`: the exception's type and message,
   such as `"ZeroDivisionError: division by zero"`.
2. Write `add_observability(app, logger)`, which adds HTTP middleware to a FastAPI app
   (`@app.middleware("http")`). For every request it must:
   - use the incoming `X-Request-ID` header if it is 8 to 64 letters, digits or hyphens, and
     otherwise make a new ID with `uuid.uuid4().hex`;
   - send the ID back in the response's `X-Request-ID` header;
   - log one INFO record with the message `"request"` and the extra fields `request_id`,
     `method`, `path`, `status` and `duration_ms` (a float: the time taken in milliseconds);
   - if the route raises an exception, log the record with `logger.exception(...)` instead
     (level ERROR, status 500), and return
     `JSONResponse({"detail": "Internal Server Error", "request_id": ...}, status_code=500)`
     with the header, so the user gets an ID to quote when they report the problem.

Check your work:  uv run pfz check m33-e2
"""

import json
import logging
import re
import time
import uuid
from datetime import UTC, datetime

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

EXTRA_FIELDS = ("request_id", "method", "path", "status", "duration_ms")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        raise NotImplementedError("write format")


def add_observability(app: FastAPI, logger: logging.Logger) -> None:
    raise NotImplementedError("write add_observability")


if __name__ == "__main__":
    import uvicorn

    log = logging.getLogger("demo")
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    demo = FastAPI()

    @demo.get("/")
    def home() -> dict:
        return {"hello": "world"}

    @demo.get("/boom")
    def boom() -> dict:
        return {"answer": 1 / 0}

    add_observability(demo, log)
    uvicorn.run(demo, port=8000)
