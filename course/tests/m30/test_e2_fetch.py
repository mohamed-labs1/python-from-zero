import asyncio
import inspect
import time

import pytest

from pfz.testing import load

ex = load("m30.e2_fetch")


class FakeNetwork:
    """Pretends to download: sleeps, counts how many fetches overlap, and fails on request."""

    def __init__(self, delay=0.05, fail=(), flaky=None):
        self.delay, self.fail, self.flaky = delay, set(fail), dict(flaky or {})
        self.in_flight = self.max_in_flight = 0
        self.calls: list[str] = []

    async def fetch(self, url):
        self.calls.append(url)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            delay = self.delay(url) if callable(self.delay) else self.delay
            await asyncio.sleep(delay)
            if url in self.fail:
                raise TimeoutError(f"{url} too slow")
            if self.flaky.get(url, 0) > 0:
                self.flaky[url] -= 1
                raise ConnectionError("dropped")
            return url.upper()
        finally:
            self.in_flight -= 1


def run(coro):
    return asyncio.run(coro)


def test_fetch_all_is_an_async_function():
    assert inspect.iscoroutinefunction(ex.fetch_all), "define it with: async def fetch_all(...)"


def test_results_come_back_in_the_order_of_the_urls():
    net = FakeNetwork(delay=lambda url: 0.1 if url == "a" else 0.01)
    assert run(ex.fetch_all(["a", "b", "c"], net.fetch)) == [("ok", "A"), ("ok", "B"), ("ok", "C")]


def test_never_more_than_limit_at_once():
    net = FakeNetwork(delay=0.02)
    run(ex.fetch_all([f"u{i}" for i in range(20)], net.fetch, limit=3))
    assert net.max_in_flight <= 3, f"{net.max_in_flight} fetches ran at once, but the limit was 3"
    assert net.max_in_flight == 3, "use all 3 slots: the fetches should run concurrently"


def test_fetches_really_run_concurrently():
    net = FakeNetwork(delay=0.2)
    start = time.perf_counter()
    run(ex.fetch_all([f"u{i}" for i in range(10)], net.fetch, limit=10))
    took = time.perf_counter() - start
    assert took < 1.0, f"10 fetches of 0.2 s took {took:.1f} s: they ran one after another"


def test_errors_are_recorded_without_stopping_the_others():
    net = FakeNetwork(fail={"b"})
    results = run(ex.fetch_all(["a", "b", "c"], net.fetch))
    assert results == [("ok", "A"), ("error", "TimeoutError: b too slow"), ("ok", "C")]


def test_failed_urls_are_retried():
    net = FakeNetwork(flaky={"b": 2})
    results = run(ex.fetch_all(["a", "b"], net.fetch, retries=2))
    assert results == [("ok", "A"), ("ok", "B")]
    assert net.calls.count("b") == 3


def test_retries_eventually_give_up():
    net = FakeNetwork(flaky={"b": 5})
    results = run(ex.fetch_all(["b"], net.fetch, retries=1))
    assert results == [("error", "ConnectionError: dropped")]
    assert net.calls.count("b") == 2


def test_no_urls_gives_an_empty_list():
    assert run(ex.fetch_all([], FakeNetwork().fetch)) == []


def test_limit_must_be_at_least_one():
    with pytest.raises(ValueError):
        run(ex.fetch_all(["a"], FakeNetwork().fetch, limit=0))
