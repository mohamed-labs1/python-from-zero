"""BM25 search over passages. Start from your solution to exercise m37-e1."""

from assistant.ingest import Passage


class Index:
    def __init__(self, passages: list[Passage]) -> None:
        raise NotImplementedError("build the index")

    def search(self, question: str, k: int = 4) -> list[tuple[Passage, float]]:
        raise NotImplementedError("write search")
