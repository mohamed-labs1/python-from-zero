"""Reference solution for m30-e2: Polite concurrent downloads."""

import asyncio


async def fetch_all(urls, fetch, limit=5, retries=0):
    if limit < 1:
        raise ValueError("limit must be at least 1")
    gate = asyncio.Semaphore(limit)

    async def one(url):
        error: Exception | None = None
        for _ in range(retries + 1):
            async with gate:  # waits here while `limit` fetches are already running
                try:
                    return ("ok", await fetch(url))
                except Exception as e:  # noqa: BLE001  (we report every kind of failure)
                    error = e
        return ("error", f"{type(error).__name__}: {error}")

    # gather runs them all concurrently and returns the results in the order given.
    return list(await asyncio.gather(*(one(u) for u in urls)))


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
