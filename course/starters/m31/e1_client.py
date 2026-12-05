"""Exercise m31-e1: A resilient API client

Networks fail in two ways: some failures go away if you try again, and some never will. A
good client retries the first kind, waiting a little longer each time, and gives up straight
away on the second. Write `get_json(client, url, *, retries=3, backoff=0.5, sleep=time.sleep)`:

1. Call `client.get(url)` (`client` is an `httpx.Client`). A successful response (any 2xx
   status: `response.is_success`) returns `response.json()`.
2. These might work next time, so retry them, up to `retries` more times: the statuses in
   `RETRY_STATUSES` and `httpx.TransportError`, which covers connection failures and timeouts.
   Before retry number n (counting from 0) wait `backoff * 2 ** n` seconds by calling
   `sleep(seconds)`, so the waits go 0.5, 1, 2, ... seconds: this is *exponential backoff*. If
   the response has a `Retry-After` header holding a number of seconds, wait that long instead.
3. Any other status (400, 401, 404, ...) won't get better by asking again: raise `ApiError`
   at once.
4. When the retries run out, raise `ApiError` too, without a last pointless sleep. Its
   `status` is the last HTTP status, or 0 if the last problem was a transport error.

Then write `get_all_pages(client, url, **kwargs)` for APIs that return results a page at a time.
Each page is JSON like `{"items": [...], "next": "https://..."}`, where `next` is `null` on the
last page. Fetch every page with `get_json` (passing it the keyword arguments) and return all
the items in order.

Why is `sleep` a parameter? So the checks can pass a fake one that records how long you
would have waited. Passing in what a function depends on is called *dependency injection*,
and it's how slow, random or networked code becomes testable.

Check your work:  uv run pfz check m31-e1
"""

import time

import httpx

RETRY_STATUSES = {429, 500, 502, 503, 504}


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def get_json(
    client: httpx.Client, url: str, *, retries: int = 3, backoff: float = 0.5, sleep=time.sleep
):
    raise NotImplementedError("write get_json")


def get_all_pages(client: httpx.Client, url: str, **kwargs) -> list:
    raise NotImplementedError("write get_all_pages")
