import pytest
from fastapi.testclient import TestClient

from pfz.testing import load

ex = load("m31.e2_notes_api")


@pytest.fixture
def api():
    return TestClient(ex.create_app())


def add(api, title="Shopping", **extra):
    r = api.post("/notes", json={"title": title, **extra})
    assert r.status_code == 201, r.text
    return r.json()


def test_creating_a_note_returns_201_and_the_note(api):
    r = api.post("/notes", json={"title": "Shopping", "body": "eggs", "tags": ["home"]})
    assert r.status_code == 201
    assert r.json() == {"id": 1, "title": "Shopping", "body": "eggs", "tags": ["home"]}


def test_body_and_tags_have_defaults(api):
    note = add(api, "Just a title")
    assert note["body"] == "" and note["tags"] == []


def test_get_one_note(api):
    add(api, "first")
    add(api, "second")
    r = api.get("/notes/2")
    assert r.status_code == 200 and r.json()["title"] == "second"


def test_a_missing_note_is_404(api):
    r = api.get("/notes/99")
    assert r.status_code == 404
    assert r.json() == {"detail": "Note not found"}


def test_list_notes_oldest_first(api):
    for t in ["a", "b", "c"]:
        add(api, t)
    assert [n["title"] for n in api.get("/notes").json()] == ["a", "b", "c"]


def test_list_notes_by_tag(api):
    add(api, "a", tags=["home", "urgent"])
    add(api, "b", tags=["work"])
    add(api, "c", tags=["home"])
    assert [n["title"] for n in api.get("/notes", params={"tag": "home"}).json()] == ["a", "c"]


def test_patch_changes_only_what_is_sent(api):
    add(api, "old", body="keep me", tags=["x"])
    r = api.patch("/notes/1", json={"title": "new"})
    assert r.status_code == 200
    assert r.json() == {"id": 1, "title": "new", "body": "keep me", "tags": ["x"]}
    assert api.get("/notes/1").json()["title"] == "new"


def test_patch_a_missing_note_is_404(api):
    assert api.patch("/notes/5", json={"title": "x"}).status_code == 404


def test_delete_returns_204_and_the_note_is_gone(api):
    add(api)
    r = api.delete("/notes/1")
    assert r.status_code == 204 and r.content == b""
    assert api.get("/notes/1").status_code == 404
    assert api.delete("/notes/1").status_code == 404


def test_ids_are_never_reused(api):
    add(api, "a")
    add(api, "b")
    api.delete("/notes/2")
    assert add(api, "c")["id"] == 3


@pytest.mark.parametrize(
    "body",
    [
        {"title": ""},
        {"title": "x" * 101},
        {"body": "no title"},
        {"title": "ok", "tags": "not a list"},
    ],
)
def test_bad_input_is_rejected_with_422(api, body):
    assert api.post("/notes", json=body).status_code == 422


def test_patch_validates_too(api):
    add(api)
    assert api.patch("/notes/1", json={"title": ""}).status_code == 422


def test_each_app_has_its_own_notes():
    a, b = TestClient(ex.create_app()), TestClient(ex.create_app())
    add(a, "only in a")
    assert b.get("/notes").json() == []


def test_there_is_a_module_level_app_for_uvicorn():
    assert ex.app is not None
