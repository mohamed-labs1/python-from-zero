"""The database: the engine, and the table of links."""

from datetime import datetime

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Link(Base):
    __tablename__ = "links"
    id: Mapped[int] = mapped_column(primary_key=True)
    # Add the columns you need: the code (unique), the url, the number of clicks
    # and when the link was created.


def make_engine(url: str) -> Engine:
    """Create an engine. SQLite needs check_same_thread=False because FastAPI runs
    your route functions in several threads."""
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args)
