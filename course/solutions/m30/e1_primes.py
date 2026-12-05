"""Reference solution for m30-e1: Prime counting on every core."""

import math
import time
from concurrent.futures import ProcessPoolExecutor


def count_primes(lo: int, hi: int) -> int:
    """A segmented sieve: cross out multiples of each small prime inside [lo, hi)."""
    lo = max(lo, 2)
    if hi <= lo:
        return 0
    limit = math.isqrt(hi - 1)
    small = bytearray([1]) * (limit + 1)  # small[i] == 1 means i might be prime
    small[:2] = b"\x00\x00"
    for i in range(2, math.isqrt(limit) + 1):
        if small[i]:
            small[i * i :: i] = bytes(len(range(i * i, limit + 1, i)))
    segment = bytearray([1]) * (hi - lo)
    for p in range(2, limit + 1):
        if small[p]:
            first = max(p * p, -(-lo // p) * p)  # the first multiple of p that is >= lo
            segment[first - lo :: p] = bytes(len(range(first, hi, p)))
    return sum(segment)


def split_range(lo: int, hi: int, parts: int) -> list[tuple[int, int]]:
    if parts < 1:
        raise ValueError("parts must be at least 1")
    n = max(hi - lo, 0)
    parts = min(parts, n)
    chunks, start = [], lo
    for i in range(parts):
        size = n // parts + (1 if i < n % parts else 0)
        chunks.append((start, start + size))
        start += size
    return chunks


def _count(bounds: tuple[int, int]) -> int:
    return count_primes(*bounds)


def count_primes_parallel(lo: int, hi: int, workers: int = 4, mp_context=None) -> int:
    chunks = split_range(lo, hi, workers)
    if not chunks:
        return 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_context) as pool:
        return sum(pool.map(_count, chunks))


if __name__ == "__main__":
    for workers in (1, 2, 4, 8):
        start = time.perf_counter()
        n = count_primes_parallel(0, 5_000_000, workers)
        print(f"{workers} worker(s): {n:,} primes in {time.perf_counter() - start:.2f} s")
