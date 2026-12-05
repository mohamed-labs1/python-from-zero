"""Your tests. Run them from projects/p12 with:  uv run pytest

This first one is an example. Write at least seven more: ingesting, searching, the prompt,
both backends (use a fake client for Claude) and every endpoint.
"""

from assistant.ingest import split_markdown


def test_a_heading_starts_a_passage():
    passages = split_markdown("# Title\n\nHello.\n\n## Part two\n\nMore text.\n", "m00-l1")
    assert [p.heading for p in passages] == ["Title", "Part two"]
