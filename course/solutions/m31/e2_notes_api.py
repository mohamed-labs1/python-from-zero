"""Reference solution for m31-e2: A notes API."""

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field


class NoteIn(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    body: str = ""
    tags: list[str] = []


class NotePatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=100)
    body: str | None = None
    tags: list[str] | None = None


class Note(NoteIn):
    id: int


def create_app() -> FastAPI:
    app = FastAPI(title="Notes")
    notes: dict[int, Note] = {}
    next_id = 1

    def find(note_id: int) -> Note:
        if note_id not in notes:
            raise HTTPException(status_code=404, detail="Note not found")
        return notes[note_id]

    @app.post("/notes", status_code=201)
    def create_note(data: NoteIn) -> Note:
        nonlocal next_id
        note = Note(id=next_id, **data.model_dump())
        notes[note.id] = note
        next_id += 1
        return note

    @app.get("/notes")
    def list_notes(tag: str | None = None) -> list[Note]:
        return [n for n in notes.values() if tag is None or tag in n.tags]

    @app.get("/notes/{note_id}")
    def get_note(note_id: int) -> Note:
        return find(note_id)

    @app.patch("/notes/{note_id}")
    def update_note(note_id: int, data: NotePatch) -> Note:
        changes = {k: v for k, v in data.model_dump(exclude_unset=True).items() if v is not None}
        note = find(note_id).model_copy(update=changes)
        notes[note_id] = note
        return note

    @app.delete("/notes/{note_id}", status_code=204)
    def delete_note(note_id: int) -> Response:
        find(note_id)
        del notes[note_id]
        return Response(status_code=204)

    return app


app = create_app()
