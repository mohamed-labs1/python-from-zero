"""Reference solution for m32-e1: Library queries."""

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
    rows = conn.execute(
        """SELECT books.title FROM books
           JOIN authors ON authors.id = books.author_id
           WHERE authors.name = ?
           ORDER BY books.year, books.title""",
        (author,),
    )
    return [title for (title,) in rows]


def top_borrowers(conn: sqlite3.Connection, n: int) -> list[tuple[str, int]]:
    return conn.execute(
        """SELECT members.name, COUNT(*) AS loans FROM loans
           JOIN members ON members.id = loans.member_id
           GROUP BY members.id
           ORDER BY loans DESC, members.name
           LIMIT ?""",
        (n,),
    ).fetchall()


def on_loan(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    return conn.execute(
        """SELECT books.title, members.name, loans.loaned_on FROM loans
           JOIN books ON books.id = loans.book_id
           JOIN members ON members.id = loans.member_id
           WHERE loans.returned_on IS NULL
           ORDER BY loans.loaned_on"""
    ).fetchall()


def overdue(conn: sqlite3.Connection, today: str, days: int = 21) -> list[tuple[str, str, int]]:
    return conn.execute(
        """SELECT members.name, books.title,
                  CAST(julianday(?) - julianday(loans.loaned_on) AS INTEGER) AS days_out
           FROM loans
           JOIN books ON books.id = loans.book_id
           JOIN members ON members.id = loans.member_id
           WHERE loans.returned_on IS NULL AND days_out > ?
           ORDER BY days_out DESC""",
        (today, days),
    ).fetchall()


def never_borrowed(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        """SELECT books.title FROM books
           LEFT JOIN loans ON loans.book_id = books.id
           WHERE loans.id IS NULL
           ORDER BY books.title"""
    )
    return [title for (title,) in rows]


def lend(conn: sqlite3.Connection, book_id: int, member_id: int, day: str) -> int:
    with conn:  # one transaction: commits at the end, or rolls back if anything raises
        out = conn.execute(
            "SELECT 1 FROM loans WHERE book_id = ? AND returned_on IS NULL", (book_id,)
        ).fetchone()
        if out:
            raise ValueError(f"book {book_id} is already on loan")
        cur = conn.execute(
            "INSERT INTO loans (book_id, member_id, loaned_on) VALUES (?, ?, ?)",
            (book_id, member_id, day),
        )
    return cur.lastrowid


if __name__ == "__main__":
    conn = connect("library.db")
    print("Created library.db. Books by Terry Pratchett:", books_by(conn, "Terry Pratchett"))
