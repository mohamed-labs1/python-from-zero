import concurrent.futures
import multiprocessing
import time

import pytest

from pfz.testing import load

ex = load("m30.e1_primes")
SPAWN = multiprocessing.get_context("spawn")  # how Windows starts processes, on any computer


@pytest.mark.parametrize(
    "lo,hi,expected",
    [
        (0, 10, 4),
        (0, 100, 25),
        (10, 20, 4),
        (2, 3, 1),
        (0, 2, 0),
        (14, 17, 0),
        (1000, 2000, 135),
        (999_000, 1_000_000, 65),
        (100, 50, 0),
    ],
)
def test_count_primes(lo, hi, expected):
    assert ex.count_primes(lo, hi) == expected


def test_count_primes_is_fast_enough():
    start = time.perf_counter()
    assert ex.count_primes(0, 1_000_000) == 78498
    assert time.perf_counter() - start < 20, "too slow: only try divisors up to the square root"


@pytest.mark.parametrize(
    "lo,hi,parts", [(0, 10, 3), (5, 105, 7), (0, 3, 5), (40, 41, 2), (0, 1000, 1)]
)
def test_split_range_covers_the_range_in_even_pieces(lo, hi, parts):
    chunks = ex.split_range(lo, hi, parts)
    assert 1 <= len(chunks) <= parts
    assert chunks[0][0] == lo and chunks[-1][1] == hi
    for (_, stop), (start, _) in zip(chunks, chunks[1:]):
        assert stop == start, "each piece must start where the previous one stopped"
    sizes = [b - a for a, b in chunks]
    assert min(sizes) >= 1 and max(sizes) - min(sizes) <= 1


def test_split_range_of_an_empty_range_is_empty():
    assert ex.split_range(7, 7, 3) == []


def test_split_range_needs_at_least_one_part():
    with pytest.raises(ValueError):
        ex.split_range(0, 10, 0)


def test_parallel_count_matches_with_spawned_processes():
    assert ex.count_primes_parallel(0, 300_000, workers=3, mp_context=SPAWN) == 25997


def test_the_work_is_shared_by_a_process_pool(monkeypatch):
    created = []
    real = concurrent.futures.ProcessPoolExecutor

    class Spy(real):
        def __init__(self, *args, **kwargs):
            created.append(kwargs.get("max_workers", args[0] if args else None))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", Spy)
    if hasattr(ex, "ProcessPoolExecutor"):
        monkeypatch.setattr(ex, "ProcessPoolExecutor", Spy)
    assert ex.count_primes_parallel(0, 50_000, workers=2, mp_context=SPAWN) == 5133
    assert created == [2], "use one ProcessPoolExecutor(max_workers=workers, ...)"
