"""The web service: POST a question, get an answer with its sources."""

import os
from collections.abc import Iterator
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from assistant.answer import ClaudeBackend, OfflineBackend
from assistant.db import Base, Interaction, make_engine
from assistant.ingest import load_course
from assistant.search import Index


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Source(BaseModel):
    n: int
    source: str
    heading: str
    score: float


class Answer(BaseModel):
    id: int
    answer: str
    sources: list[Source]
    backend: str


class Feedback(BaseModel):
    id: int
    helpful: bool


def choose_backend():
    """Claude when credentials are configured, otherwise the free offline backend."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ASSISTANT_BACKEND") == "claude":
        return ClaudeBackend()
    return OfflineBackend()


def create_app(
    lessons_dir: str | Path | None = None, database_url: str | None = None, backend=None
) -> FastAPI:
    passages = load_course(lessons_dir)
    index = Index(passages)
    engine = make_engine(database_url or os.environ.get("DATABASE_URL", "sqlite:///./assistant.db"))
    Base.metadata.create_all(engine)
    make_session = sessionmaker(engine)
    backend = backend or choose_backend()
    app = FastAPI(title="Ask the course")

    def db() -> Iterator[Session]:
        with make_session() as session:
            yield session

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "passages": len(passages)}

    @app.post("/ask")
    def ask(q: Question, session: Session = Depends(db)) -> Answer:
        hits = index.search(q.question, k=4)
        text = backend.answer(q.question, hits)
        record = Interaction(question=q.question, answer=text, backend=backend.name)
        session.add(record)
        session.commit()
        sources = [
            Source(n=n, source=p.source, heading=p.heading, score=round(s, 3))
            for n, (p, s) in enumerate(hits, start=1)
        ]
        return Answer(id=record.id, answer=text, sources=sources, backend=backend.name)

    @app.post("/feedback", status_code=204)
    def feedback(f: Feedback, session: Session = Depends(db)) -> Response:
        record = session.get(Interaction, f.id)
        if record is None:
            raise HTTPException(404, "No such question")
        record.helpful = f.helpful
        session.commit()
        return Response(status_code=204)

    @app.get("/stats")
    def stats(session: Session = Depends(db)) -> dict:
        count = session.scalar(select(func.count()).select_from(Interaction))
        helpful = session.scalar(select(func.count()).where(Interaction.helpful.is_(True)))
        unhelpful = session.scalar(select(func.count()).where(Interaction.helpful.is_(False)))
        return {"questions": count, "helpful": helpful, "not_helpful": unhelpful}

    return app
