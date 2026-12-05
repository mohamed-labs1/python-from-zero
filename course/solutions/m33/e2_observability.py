"""Reference solution for m33-e2: Request IDs, timing and JSON logs."""

import json
import logging
import re
import time
import uuid
from datetime import UTC, datetime

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

EXTRA_FIELDS = ("request_id", "method", "path", "status", "duration_ms")
VALID_ID = re.compile(r"[A-Za-z0-9-]{8,64}")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        when = datetime.fromtimestamp(record.created, UTC)
        data = {
            "time": when.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for name in EXTRA_FIELDS:
            if hasattr(record, name):
                data[name] = getattr(record, name)
        if record.exc_info and record.exc_info[1] is not None:
            error = record.exc_info[1]
            data["error"] = f"{type(error).__name__}: {error}"
        return json.dumps(data)


def add_observability(app: FastAPI, logger: logging.Logger) -> None:
    @app.middleware("http")
    async def observe(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if VALID_ID.fullmatch(incoming) else uuid.uuid4().hex
        fields = {"request_id": request_id, "method": request.method, "path": request.url.path}
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            fields.update(status=500, duration_ms=(time.perf_counter() - start) * 1000)
            logger.exception("request", extra=fields)
            response = JSONResponse(
                {"detail": "Internal Server Error", "request_id": request_id}, status_code=500
            )
        else:
            fields.update(
                status=response.status_code, duration_ms=(time.perf_counter() - start) * 1000
            )
            logger.info("request", extra=fields)
        response.headers["X-Request-ID"] = request_id
        return response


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
