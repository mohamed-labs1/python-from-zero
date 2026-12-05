"""The web service: shorten links, redirect, count clicks."""

import os
import secrets
import string
from collections.abc import Iterator
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from shortener.db import Base, Link, make_engine

ALPHABET = string.ascii_letters + string.digits
RESERVED = {"links", "health", "docs", "redoc", "openapi.json"}


class LinkIn(BaseModel):
    url: str = Field(max_length=2048)
    code: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{4,32}$")

    @field_validator("url")
    @classmethod
    def must_be_a_web_address(cls, value: str) -> str:
        parts = urlsplit(value)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or any(c.isspace() for c in value)
        ):
            raise ValueError("must be an http:// or https:// address with a host name")
        return value


class LinkOut(BaseModel):
    code: str
    url: str
    short_url: str


class Stats(BaseModel):
    code: str
    url: str
    clicks: int
    created_at: str


def new_code(length: int = 7) -> str:
    return "".join(secrets.choice(ALPHABET) for _ in range(length))


def create_app(database_url: str | None = None) -> FastAPI:
    url = database_url or os.environ.get("DATABASE_URL", "sqlite:///./links.db")
    engine = make_engine(url)
    Base.metadata.create_all(engine)
    make_session = sessionmaker(engine)
    app = FastAPI(title="Link shortener")

    def db() -> Iterator[Session]:
        with make_session() as session:
            yield session

    @app.get("/health")
    def health(session: Session = Depends(db)) -> dict:
        session.execute(text("SELECT 1"))
        return {"status": "ok", "database": "ok"}

    @app.post("/links", status_code=201)
    def shorten(data: LinkIn, request: Request, session: Session = Depends(db)) -> LinkOut:
        if data.code and data.code in RESERVED:
            raise HTTPException(409, "Code already taken")
        for _ in range(10):  # a clash is astronomically rare, but possible: try again
            link = Link(code=data.code or new_code(), url=data.url)
            session.add(link)
            try:
                session.commit()
                break
            except IntegrityError:
                session.rollback()
                if data.code:
                    raise HTTPException(409, "Code already taken") from None
        else:
            raise HTTPException(503, "Could not make a unique code, try again")
        return LinkOut(code=link.code, url=link.url, short_url=f"{request.base_url}{link.code}")

    def find(session: Session, code: str) -> Link:
        link = session.scalar(select(Link).where(Link.code == code))
        if link is None:
            raise HTTPException(404, "Link not found")
        return link

    @app.get("/links/{code}/stats")
    def stats(code: str, session: Session = Depends(db)) -> Stats:
        link = find(session, code)
        return Stats(
            code=link.code, url=link.url, clicks=link.clicks, created_at=link.created_at.isoformat()
        )

    @app.get("/{code}")
    def visit(code: str, session: Session = Depends(db)) -> RedirectResponse:
        link = find(session, code)
        # The database adds 1, so two visits at the same moment can't lose a click.
        session.execute(update(Link).where(Link.id == link.id).values(clicks=Link.clicks + 1))
        session.commit()
        return RedirectResponse(link.url, status_code=307)

    return app
