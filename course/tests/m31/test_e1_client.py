import httpx
import pytest

from pfz.testing import load

ex = load("m31.e1_client")


class Script:
    """A fake server: answers requests from a list, in order, and remembers what was asked."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.urls: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.urls.append(str(request.url))
        answer = self.answers.pop(0)
        if isinstance(answer, type) and issubclass(answer, Exception):
            raise answer("simulated failure", request=request)
        status, body, *headers = answer
        return httpx.Response(status, json=body, headers=headers[0] if headers else None)


def client(script):
    return httpx.Client(transport=httpx.MockTransport(script), base_url="https://api.test")


class Clock:
    def __init__(self):
        self.waits: list[float] = []

    def __call__(self, seconds):
        self.waits.append(seconds)


def test_a_successful_response_returns_its_json():
    s, clock = Script((200, {"name": "Ada"})), Clock()
    assert ex.get_json(client(s), "/users/1", sleep=clock) == {"name": "Ada"}
    assert clock.waits == []


def test_a_server_error_is_retried():
    s, clock = Script((503, None), (200, [1, 2])), Clock()
    assert ex.get_json(client(s), "/x", sleep=clock) == [1, 2]
    assert len(s.urls) == 2
    assert clock.waits == [0.5]


def test_waits_double_each_time():
    s, clock = Script((500, None), (502, None), (504, None), (200, "ok")), Clock()
    assert ex.get_json(client(s), "/x", retries=3, sleep=clock) == "ok"
    assert clock.waits == [0.5, 1.0, 2.0]


def test_backoff_sets_the_first_wait():
    s, clock = Script((500, None), (500, None), (200, "ok")), Clock()
    ex.get_json(client(s), "/x", backoff=1, sleep=clock)
    assert clock.waits == [1, 2]


def test_gives_up_when_the_retries_run_out():
    s, clock = Script(*[(503, None)] * 3), Clock()
    with pytest.raises(ex.ApiError) as e:
        ex.get_json(client(s), "/x", retries=2, sleep=clock)
    assert e.value.status == 503
    assert len(s.urls) == 3, "1 try plus 2 retries"
    assert clock.waits == [0.5, 1.0], "don't sleep after the last attempt"


def test_client_errors_are_not_retried():
    s, clock = Script((404, {"detail": "not found"})), Clock()
    with pytest.raises(ex.ApiError) as e:
        ex.get_json(client(s), "/missing", sleep=clock)
    assert e.value.status == 404
    assert len(s.urls) == 1 and clock.waits == []


def test_retry_after_says_how_long_to_wait():
    s, clock = Script((429, None, {"Retry-After": "7"}), (200, "ok")), Clock()
    assert ex.get_json(client(s), "/x", sleep=clock) == "ok"
    assert clock.waits == [7]


def test_connection_failures_are_retried():
    s, clock = Script(httpx.ConnectError, httpx.ReadTimeout, (200, "ok")), Clock()
    assert ex.get_json(client(s), "/x", sleep=clock) == "ok"
    assert clock.waits == [0.5, 1.0]


def test_status_is_0_when_the_network_never_answers():
    s, clock = Script(*[httpx.ConnectError] * 2), Clock()
    with pytest.raises(ex.ApiError) as e:
        ex.get_json(client(s), "/x", retries=1, sleep=clock)
    assert e.value.status == 0


def test_api_error_is_an_exception():
    assert issubclass(ex.ApiError, Exception)


def test_get_all_pages_follows_next_links():
    s = Script(
        (200, {"items": [1, 2], "next": "https://api.test/things?page=2"}),
        (200, {"items": [3], "next": "https://api.test/things?page=3"}),
        (200, {"items": [4, 5], "next": None}),
    )
    assert ex.get_all_pages(client(s), "/things") == [1, 2, 3, 4, 5]
    assert s.urls[1:] == ["https://api.test/things?page=2", "https://api.test/things?page=3"]


def test_get_all_pages_passes_options_to_get_json():
    s, clock = (
        Script(
            (200, {"items": [1], "next": "/p2"}), (503, None), (200, {"items": [2], "next": None})
        ),
        Clock(),
    )
    assert ex.get_all_pages(client(s), "/p1", sleep=clock, backoff=0.1) == [1, 2]
    assert clock.waits == [0.1]
