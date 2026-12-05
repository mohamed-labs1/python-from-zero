"""Turn a question and the passages found for it into an answer."""

from assistant.ingest import Passage

MODEL = "claude-opus-5-5"
NOT_FOUND = "I couldn't find that in the course."
REFUSED = "Sorry, I can't help with that question."

SYSTEM = ""  # write the system prompt: see the brief

Hits = list[tuple[Passage, float]]


def build_prompt(question: str, hits: Hits) -> str:
    raise NotImplementedError("write build_prompt")


class OfflineBackend:
    name = "offline"

    def answer(self, question: str, hits: Hits) -> str:
        raise NotImplementedError("write the offline answer")


class ClaudeBackend:
    name = "claude"

    def __init__(self, client=None, model: str = MODEL) -> None:
        if client is None:
            import anthropic  # only needed when this backend is used

            client = anthropic.Anthropic()
        self.client, self.model = client, model

    def answer(self, question: str, hits: Hits) -> str:
        raise NotImplementedError("ask Claude")
