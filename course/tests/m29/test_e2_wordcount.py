import subprocess
import sys

import pytest

from pfz.testing import load

ex = load("m29.e2_wordcount")


@pytest.fixture
def files(tmp_path):
    a = tmp_path / "a.txt"
    a.write_text("The cat sat on the mat.\nThe cat's hat!", encoding="utf-8")
    b = tmp_path / "b.txt"
    b.write_text("A dog and a cat", encoding="utf-8")
    return str(a), str(b)


def run(capsys, args):
    code = ex.main(args)
    out, err = capsys.readouterr()
    return code, out.splitlines(), err


def test_counts_one_file(capsys, files):
    code, lines, _ = run(capsys, [files[0]])
    assert code == 0
    assert lines[0] == "total: 9 words"
    assert lines[1:4] == ["The: 2", "cat: 1", "cat's: 1"]


def test_counts_several_files_together(capsys, files):
    code, lines, _ = run(capsys, [files[0], files[1], "--top", "2"])
    assert code == 0
    assert lines == ["total: 14 words", "The: 2", "cat: 2"]


def test_ties_are_in_alphabetical_order(capsys, files):
    _, lines, _ = run(capsys, [files[1]])
    assert lines == ["total: 5 words", "A: 1", "a: 1", "and: 1", "cat: 1", "dog: 1"]


def test_ignore_case_counts_words_together(capsys, files):
    _, lines, _ = run(capsys, [files[0], files[1], "--ignore-case", "--top", "3"])
    assert lines == ["total: 14 words", "the: 3", "a: 2", "cat: 2"]


def test_min_length_filters_words_and_the_total(capsys, files):
    _, lines, _ = run(capsys, [files[0], "--min-length", "4"])
    assert lines == ["total: 1 words", "cat's: 1"]


def test_words_with_accents_are_read_as_utf8(capsys, tmp_path):
    p = tmp_path / "fr.txt"
    p.write_bytes("café café naïve".encode())
    _, lines, _ = run(capsys, [str(p)])
    assert lines[:2] == ["total: 3 words", "café: 2"]


def test_a_missing_file_is_an_error_on_stderr(capsys, files, tmp_path):
    missing = str(tmp_path / "missing.txt")
    code, lines, err = run(capsys, [files[0], missing])
    assert code == 2
    assert lines == [], "print nothing to standard output when a file can't be read"
    assert f"wordcount: cannot read {missing}" in err


def test_a_file_that_is_not_utf8_is_an_error(capsys, tmp_path):
    p = tmp_path / "binary.dat"
    p.write_bytes(bytes([0xFF, 0xFE, 0x00, 0x81]) * 10)
    code, _, err = run(capsys, [str(p)])
    assert code == 2 and "cannot read" in err


@pytest.mark.parametrize("top", ["0", "-3"])
def test_top_must_be_at_least_one(capsys, files, top):
    with pytest.raises(SystemExit) as e:
        ex.main([files[0], "--top", top])
    assert e.value.code == 2


def test_it_runs_as_a_program(files):
    p = subprocess.run(
        [sys.executable, ex.__file__, files[1], "--top", "1"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p.returncode == 0, p.stderr
    assert p.stdout.splitlines() == ["total: 5 words", "A: 1"]
