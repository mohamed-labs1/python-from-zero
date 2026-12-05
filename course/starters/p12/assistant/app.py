"""The web service: POST a question, get an answer with its sources."""

from pathlib import Path

from fastapi import FastAPI


def create_app(
    lessons_dir: str | Path | None = None, database_url: str | None = None, backend=None
) -> FastAPI:
    app = FastAPI(title="Ask the course")
    # Load the passages, build the index, set up the database and the backend,
    # then add the routes: POST /ask, POST /feedback, GET /stats and GET /health.
    return app
