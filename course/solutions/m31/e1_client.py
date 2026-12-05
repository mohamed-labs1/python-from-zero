"""Reference solution for m31-e1: A resilient API client."""

import time

import httpx

RETRY_STATUSES = {429, 500, 502, 503, 504}


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return float(response.headers["Retry-After"])
    except (KeyError, ValueError):  # missing, or an HTTP date rather than a number
        return None


def get_json(
    client: httpx.Client, url: str, *, retries: int = 3, backoff: float = 0.5, sleep=time.sleep
):
    status, problem = 0, ""
    for attempt in range(retries + 1):
        wait = backoff * 2**attempt
        try:
            response = client.get(url)
        except httpx.TransportError as e:
            status, problem = 0, f"{type(e).__name__}: {e}"
        else:
            if response.is_success:
                return response.json()
            status, problem = response.status_code, f"HTTP {response.status_code} from {url}"
            if status not in RETRY_STATUSES:
                raise ApiError(status, problem)
            wait = _retry_after(response) or wait
        if attempt < retries:
            sleep(wait)
    raise ApiError(status, f"gave up after {retries + 1} attempts: {problem}")


def get_all_pages(client: httpx.Client, url: str, **kwargs) -> list:
    items: list = []
    next_url: str | None = url
    while next_url:
        page = get_json(client, next_url, **kwargs)
        items.extend(page["items"])
        next_url = page.get("next")
    return items
