"""Every question asked, its answer, and whether the student found it helpful."""

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


# Add an Interaction model: the question, the answer, the backend's name, the feedback
# (helpful: True, False, or None before any feedback) and when it was asked.


def make_engine(url: str) -> Engine:
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args)
