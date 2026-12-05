"""Exercise m31-e2: A notes API

Build a small web API with FastAPI that keeps notes in memory. A note is JSON like
`{"id": 1, "title": "Shopping", "body": "eggs", "tags": ["home"]}`.

| Request | What it does | Answer |
|---|---|---|
| POST /notes | create a note from JSON with title, body and tags | 201 and the new note |
| GET /notes | every note, oldest first; GET /notes?tag=home keeps notes with that tag | 200 and a list |
| GET /notes/{id} | one note | 200 and the note, or 404 |
| PATCH /notes/{id} | change any of title, body and tags | 200 and the note, or 404 |
| DELETE /notes/{id} | delete the note | 204 with an empty body, or 404 |

1. `create_app()` returns a new app each time it's called, with its own empty store of notes
   (the checks build a fresh app for every test). Put the routes inside `create_app`.
2. Ids start at 1 and are never reused, even after a delete.
3. `title` is required and must be 1 to 100 characters long. `body` defaults to `""` and
   `tags` to `[]`. Declare these rules in Pydantic models, for example
   `title: str = Field(min_length=1, max_length=100)`, and FastAPI rejects bad input with a
   `422` response by itself.
4. A note that doesn't exist gets `404` with the JSON `{"detail": "Note not found"}`: raise
   `HTTPException(status_code=404, detail="Note not found")`.

Try it in your browser: run
`uv run uvicorn exercises.m31.e2_notes_api:app --reload`
and open http://127.0.0.1:8000/docs, where FastAPI has written interactive documentation for you.

Check your work:  uv run pfz check m31-e2
"""

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field


def create_app() -> FastAPI:
    app = FastAPI(title="Notes")
    notes: dict[int, dict] = {}
    # Your routes go here, inside create_app, so that every app gets its own notes.
    return app


app = create_app()
