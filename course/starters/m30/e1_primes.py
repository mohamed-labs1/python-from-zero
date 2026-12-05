"""Exercise m30-e1: Prime counting on every core

Counting primes is pure calculation (CPU-bound work), so threads can't speed it up in
standard Python: the Global Interpreter Lock lets only one thread run Python code at a
time. Processes can, because each has its own interpreter and runs on its own core.

1. `count_primes(lo, hi)` returns how many primes p satisfy `lo <= p < hi`. It must count the
   primes below 1,000,000 in a few seconds on one core: try only divisors up to the square
   root, or (much faster) use a sieve.
2. `split_range(lo, hi, parts)` splits the numbers from lo up to hi into at most `parts`
   consecutive `(start, stop)` pairs that cover the range exactly. Sizes may differ by at
   most 1 and no pair may be empty, so `split_range(0, 10, 3)` could be
   `[(0, 4), (4, 7), (7, 10)]`. An empty range gives `[]`; `parts` below 1 raises ValueError.
3. `count_primes_parallel(lo, hi, workers=4, mp_context=None)` splits the range into
   `workers` parts, counts each part in another process with
   `ProcessPoolExecutor(max_workers=workers, mp_context=mp_context)`, and adds up the answers.

The checks pass `mp_context=multiprocessing.get_context("spawn")`, which is how Windows
always starts processes: every worker imports your file afresh, so `count_primes` must be an
ordinary function at the top level of the file, and the timing code must stay under
`if __name__ == "__main__":`.

When the checks pass, run the file to see the speed-up on your machine:
`uv run python exercises/m30/e1_primes.py`. If you wrote a sieve, it may be so fast that
starting the processes costs more than the counting. That's a real lesson too: parallel
work only pays when each piece of work is big compared with the cost of sharing it out.

Check your work:  uv run pfz check m30-e1
"""

import time
from concurrent.futures import ProcessPoolExecutor


def count_primes(lo: int, hi: int) -> int:
    raise NotImplementedError("write count_primes")


def split_range(lo: int, hi: int, parts: int) -> list[tuple[int, int]]:
    raise NotImplementedError("write split_range")


def count_primes_parallel(lo: int, hi: int, workers: int = 4, mp_context=None) -> int:
    raise NotImplementedError("write count_primes_parallel")


if __name__ == "__main__":
    for workers in (1, 2, 4, 8):
        start = time.perf_counter()
        n = count_primes_parallel(0, 5_000_000, workers)
        print(f"{workers} worker(s): {n:,} primes in {time.perf_counter() - start:.2f} s")
