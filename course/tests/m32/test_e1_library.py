import sqlite3

import pytest

from pfz.testing import load

ex = load("m32.e1_library")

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


@pytest.fixture
def conn(tmp_path):
    c = sqlite3.connect(tmp_path / "library.db")
    c.executescript(SCHEMA + SAMPLE)
    c.commit()
    yield c
    c.close()


def test_books_by_an_author_oldest_first(conn):
    assert ex.books_by(conn, "Terry Pratchett") == ["Mort", "Guards! Guards!", "Small Gods"]


def test_books_by_an_unknown_author(conn):
    assert ex.books_by(conn, "Nobody") == []


def test_values_are_passed_as_parameters(conn):
    assert ex.books_by(conn, "x' OR '1'='1") == [], "build the query with ?, not with f-strings"


def test_top_borrowers(conn):
    assert ex.top_borrowers(conn, 3) == [("Amara", 3), ("Ben", 2), ("Chen", 2)]
    assert ex.top_borrowers(conn, 1) == [("Amara", 3)]


def test_members_who_never_borrowed_are_not_top_borrowers(conn):
    assert "Dana" not in [name for name, _ in ex.top_borrowers(conn, 10)]


def test_books_on_loan(conn):
    assert ex.on_loan(conn) == [
        ("Kindred", "Ben", "2026-02-10"),
        ("The Left Hand of Darkness", "Amara", "2026-03-01"),
        ("A Wizard of Earthsea", "Ben", "2026-03-15"),
        ("Mort", "Chen", "2026-03-20"),
    ]


def test_overdue_loans_longest_first(conn):
    assert ex.overdue(conn, "2026-03-25") == [
        ("Ben", "Kindred", 43),
        ("Amara", "The Left Hand of Darkness", 24),
    ]


def test_overdue_means_more_than_the_limit(conn):
    assert ex.overdue(conn, "2026-03-22", days=21) == [("Ben", "Kindred", 40)]
    assert ex.overdue(conn, "2026-03-25", days=30) == [("Ben", "Kindred", 43)]


def test_books_never_borrowed(conn):
    assert ex.never_borrowed(conn) == ["Parable of the Sower", "The Dispossessed"]


def test_lend_a_book_that_is_in(conn):
    loan_id = ex.lend(conn, 3, 4, "2026-03-25")
    assert loan_id == 8
    assert ("The Dispossessed", "Dana", "2026-03-25") in ex.on_loan(conn)
    assert ex.never_borrowed(conn) == ["Parable of the Sower"]


def test_a_returned_book_can_be_lent_again(conn):
    assert ex.lend(conn, 5, 2, "2026-03-25") == 8


def test_lending_a_book_that_is_out_raises_and_changes_nothing(conn):
    before = conn.execute("SELECT COUNT(*) FROM loans").fetchone()[0]
    with pytest.raises(ValueError):
        ex.lend(conn, 6, 1, "2026-03-25")
    assert conn.execute("SELECT COUNT(*) FROM loans").fetchone()[0] == before


def test_lend_commits_the_loan(conn, tmp_path):
    ex.lend(conn, 7, 4, "2026-03-25")
    other = sqlite3.connect(tmp_path / "library.db")  # a second connection only sees committed data
    try:
        assert other.execute("SELECT COUNT(*) FROM loans WHERE book_id = 7").fetchone()[0] == 1
    finally:
        other.close()
