"""Exercise m30-e2: Polite concurrent downloads

Downloading is I/O-bound: the program spends most of its time waiting for the network, so
it can wait for many downloads at once. Write `fetch_all(urls, fetch, limit=5, retries=0)`,
an `async` function that:

1. Calls `await fetch(url)` for every url. `fetch` is an async function you're given; in the
   checks it's a fake that sleeps instead of using the network.
2. Runs the fetches concurrently, not one after another, but never more than `limit` at the
   same time, so you don't overload the server. An `asyncio.Semaphore(limit)` does exactly
   this. A `limit` below 1 raises ValueError.
3. Returns one result per url, **in the same order as `urls`**: `("ok", value)` when fetch
   returned a value, or `("error", "TypeName: message")` when it raised an exception, for
   example `("error", "TimeoutError: too slow")`. One failure must not stop the others.
4. Tries a failed url again, up to `retries` more times, before recording the error.

When the checks pass, run the file to fetch three real web pages with httpx:
`uv run python exercises/m30/e2_fetch.py`

Check your work:  uv run pfz check m30-e2
"""

import asyncio


async def fetch_all(urls, fetch, limit=5, retries=0):
    raise NotImplementedError("write fetch_all")


if __name__ == "__main__":
    import httpx

    async def demo() -> None:
        async with httpx.AsyncClient(timeout=10, follow_redirects=True) as client:

            async def fetch(url: str) -> int:
                response = await client.get(url)
                response.raise_for_status()
                return len(response.text)

            urls = ["https://www.python.org", "https://docs.python.org/3/", "https://pypi.org"]
            for url, result in zip(urls, await fetch_all(urls, fetch, limit=2)):
                print(url, result)

    asyncio.run(demo())
