"""Exercise m32-e1: Library queries

A library keeps its records in SQLite with these four tables (the full schema is in
`SCHEMA` below):

```text
authors(id, name)              books(id, title, author_id, year)
members(id, name)              loans(id, book_id, member_id, loaned_on, returned_on)
```

Dates are text like `"2026-03-14"`, and `returned_on` is `NULL` while a book is still out.
Write each function with one SQL query (`lend` needs two), and always pass values as
parameters with `?`, never by pasting them into the SQL text, which is how SQL injection happens.

1. `books_by(conn, author)`: titles by the author with exactly that name, oldest first
   (same year: by title).
2. `top_borrowers(conn, n)`: the `n` members with the most loans, as `(name, count)`
   tuples, most first, ties by name. Members who never borrowed aren't listed.
3. `on_loan(conn)`: the books out right now, as `(title, member name, loaned_on)` tuples,
   earliest loan first.
4. `overdue(conn, today, days=21)`: loans still out for more than `days` days on the date
   `today`, as `(member name, title, days out)` tuples, longest first. SQLite's `julianday()`
   turns a date into a number of days: `julianday('2026-03-14') - julianday('2026-03-01')`
   is `13.0`. Make the days out a whole number with `CAST(... AS INTEGER)`.
5. `never_borrowed(conn)`: titles of the books that have never been lent, A to Z. (A `LEFT
   JOIN` keeps books with no matching loans; their loan columns are `NULL`.)
6. `lend(conn, book_id, member_id, day)`: record a new loan and return its id
   (`cursor.lastrowid`). If the book is out, raise `ValueError` and change nothing. Commit,
   so the loan is saved for good.

Explore first: run `uv run python exercises/m32/e1_library.py` to create `library.db` with the
sample data, then open it with `uv run python -m sqlite3 library.db` and try queries by hand.

Check your work:  uv run pfz check m32-e1
"""

import sqlite3

SCHEMA = """
CREATE TABLE authors (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE books (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    author_id INTEGER NOT NULL REFERENCES authors(id),
    year INTEGER
);
CREATE TABLE members (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE loans (
    id INTEGER PRIMARY KEY,
    book_id INTEGER NOT NULL REFERENCES books(id),
    member_id INTEGER NOT NULL REFERENCES members(id),
    loaned_on TEXT NOT NULL,
    returned_on TEXT
);
"""

SAMPLE = """
INSERT INTO authors VALUES (1, 'Ursula K. Le Guin'), (2, 'Terry Pratchett'), (3, 'Octavia E. Butler');
INSERT INTO books VALUES
    (1, 'A Wizard of Earthsea', 1, 1968), (2, 'The Left Hand of Darkness', 1, 1969),
    (3, 'The Dispossessed', 1, 1974), (4, 'Guards! Guards!', 2, 1989), (5, 'Small Gods', 2, 1992),
    (6, 'Kindred', 3, 1979), (7, 'Parable of the Sower', 3, 1993), (8, 'Mort', 2, 1987);
INSERT INTO members VALUES (1, 'Amara'), (2, 'Ben'), (3, 'Chen'), (4, 'Dana');
INSERT INTO loans VALUES
    (1, 1, 1, '2026-01-05', '2026-01-20'), (2, 4, 1, '2026-02-01', '2026-02-15'),
    (3, 6, 2, '2026-02-10', NULL), (4, 2, 1, '2026-03-01', NULL),
    (5, 5, 3, '2026-03-10', '2026-03-12'), (6, 1, 2, '2026-03-15', NULL),
    (7, 8, 3, '2026-03-20', NULL);
"""


def connect(path: str = ":memory:") -> sqlite3.Connection:
    """A connection with the schema and the sample rows, for trying things out."""
    conn = sqlite3.connect(path)
    if not conn.execute("SELECT name FROM sqlite_master WHERE name = 'books'").fetchone():
        conn.executescript(SCHEMA + SAMPLE)
    return conn


def books_by(conn: sqlite3.Connection, author: str) -> list[str]:
    raise NotImplementedError("write books_by")


def top_borrowers(conn: sqlite3.Connection, n: int) -> list[tuple[str, int]]:
    raise NotImplementedError("write top_borrowers")


def on_loan(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    raise NotImplementedError("write on_loan")


def overdue(conn: sqlite3.Connection, today: str, days: int = 21) -> list[tuple[str, str, int]]:
    raise NotImplementedError("write overdue")


def never_borrowed(conn: sqlite3.Connection) -> list[str]:
    raise NotImplementedError("write never_borrowed")


def lend(conn: sqlite3.Connection, book_id: int, member_id: int, day: str) -> int:
    raise NotImplementedError("write lend")


if __name__ == "__main__":
    conn = connect("library.db")
    print("Created library.db. Books by Terry Pratchett:", books_by(conn, "Terry Pratchett"))
