"""The web service. Read the project brief in README.md first."""

import os

from fastapi import FastAPI

from shortener.db import Base, make_engine


def create_app(database_url: str | None = None) -> FastAPI:
    """Build the app. The checks call this with a temporary SQLite database."""
    url = database_url or os.environ.get("DATABASE_URL", "sqlite:///./links.db")
    engine = make_engine(url)
    Base.metadata.create_all(engine)
    app = FastAPI(title="Link shortener")

    # Your routes go here.

    return app
