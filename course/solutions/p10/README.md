# Project 10: Ship it, a link shortener

Build a web service that turns long links into short ones, like `https://sho.rt/Xk3p9Qa`,
store them in a database, test it, and package it so it runs anywhere with Docker. This
project uses everything from Modules 29 to 33.

## What it must do

1. **Shorten.** `POST /links` with JSON `{"url": "https://example.com/a/long/path"}` returns
   `201` and `{"code": "Xk3p9Qa", "url": "...", "short_url": "http://127.0.0.1:8000/Xk3p9Qa"}`.
   - The URL must start with `http://` or `https://`, have a host name, contain no spaces and be
     at most 2,048 characters long. Otherwise answer `422`. Store it exactly as given.
   - Codes are 7 random letters and digits, made with the `secrets` module (never `random`
     for anything users can guess at). Two links must never get the same code.
   - The client may choose its own code: `{"url": "...", "code": "my-talk"}`. It must be 4 to 32
     letters, digits, `-` or `_` (otherwise `422`). If it's taken, or it's one of your own
     paths (`links`, `health`, `docs`, `redoc`, `openapi.json`), answer `409` with
     `{"detail": "Code already taken"}`.
2. **Redirect.** `GET /{code}` answers `307` with a `Location` header pointing at the stored URL,
   and adds 1 to the link's click count. An unknown code gets `404` with `{"detail": "Link not found"}`.
3. **Stats.** `GET /links/{code}/stats` returns `{"code", "url", "clicks", "created_at"}`, where
   `created_at` is an ISO 8601 date and time. Unknown codes get `404`.
4. **Health.** `GET /health` runs `SELECT 1` on the database and returns
   `{"status": "ok", "database": "ok"}`.
5. **Storage.** Links are stored with SQLAlchemy, so they survive restarts. `create_app(database_url=None)`
   in `shortener/app.py` builds the app; when `database_url` is `None` it reads the
   `DATABASE_URL` environment variable, and uses `sqlite:///./links.db` if that isn't set.
   The same code must work with PostgreSQL.
6. **Your tests.** Write at least 5 tests of your own in `tests/`. They must pass, and they must
   not use the network or your real database (use a temporary SQLite file: pytest's `tmp_path`).
7. **Docker.** A `Dockerfile` that builds an image running the service on port 8000 as a
   non-root user, and a `compose.yaml` that runs it together with PostgreSQL.
8. **Docs.** Add a section to this README called `## Running it`, explaining how to run the
   service on your machine, and with Docker Compose.

## How to work on it

Run the service while you build it (from this folder, `projects/p10`):

```text
uv run uvicorn shortener.app:create_app --factory --reload
```

then open http://127.0.0.1:8000/docs. `--factory` tells uvicorn that `create_app` is a function
that builds the app. Run your own tests with `uv run pytest`, and the course's checks from the
repository's top folder with `uv run pfz check p10`.

## Hints

- SQLite and FastAPI need one extra setting to share a connection between threads:
  `make_engine` in `shortener/db.py` already does it.
- Counting clicks with `link.clicks += 1` can lose clicks when two requests arrive at once.
  `UPDATE links SET clicks = clicks + 1 WHERE code = ...` can't, because the database does
  the adding. In SQLAlchemy: `update(Link).where(Link.code == code).values(clicks=Link.clicks + 1)`.
- Create the tables when the app starts: `Base.metadata.create_all(engine)` in `create_app`.
- `request.base_url` is the address the client used to reach you, so it gives you the start
  of `short_url`.

## Running it

On your machine, from `projects/p10`:

```text
uv run uvicorn shortener.app:create_app --factory --reload
```

The links are stored in `links.db` (SQLite) unless you set `DATABASE_URL`. Open
http://127.0.0.1:8000/docs to try the API, and run the tests with `uv run pytest`.

With Docker Compose, which also starts PostgreSQL:

```text
docker compose up --build
```

Then visit http://127.0.0.1:8000/docs. Stop it with Ctrl+C, and remove everything, data
included, with `docker compose down -v`.
