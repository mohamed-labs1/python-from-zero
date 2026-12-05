"""Exercise m36-e2: Tokens in, text out

A language model maps a sequence of token ids to scores (logits) for what comes next. Around
the model you need three more pieces: a tokenizer, a way to cut training examples out of the
text, and a way to turn scores into new text. Write them all.

1. `CharTokenizer(text)` uses single characters as tokens. Its vocabulary is the sorted list
   of distinct characters in `text`, stored as `self.chars`, so token id i means `self.chars[i]`.
   `vocab_size` is a property giving the number of characters. `encode(text)` returns a list of
   ids, raising `ValueError` for a character not in the vocabulary; `decode(ids)` turns ids back
   into a string.
2. `get_batch(data, block_size, batch_size, generator=None)` takes the whole encoded text as a
   1-D int64 tensor and returns `(x, y)`, both of shape (batch_size, block_size). Each row of
   `x` is a window of `block_size` tokens starting at a random position, chosen with
   `torch.randint(..., generator=generator)`; the same row of `y` is the same window shifted
   one token on, so `y[b, t]` is the token that follows `x[b, t]`. Keep every window inside the
   data.
3. `sample_next(logits, temperature=1.0, top_k=None, generator=None)` picks the next token for
   each row of `logits` (shape (B, V)) and returns a (B,) tensor of ids:
   - `temperature == 0` means *greedy*: always take the highest score (`argmax`);
   - otherwise divide the logits by `temperature` (below 1 is more predictable, above 1 more
     surprising); if `top_k` is given, set every logit outside the k largest of its row to `-inf`;
     then softmax, and draw with `torch.multinomial(probs, 1, generator=generator)`.
4. `generate(model, idx, max_new_tokens, block_size, temperature=1.0, top_k=None, generator=None)`
   extends each sequence in `idx` (shape (B, T)) by `max_new_tokens` tokens and returns the
   longer tensor. Put the model in eval mode and run it without gradients (decorate the
   function with `@torch.no_grad()`). Each step: give the model only the last `block_size`
   tokens (it can't handle more), take the logits at the last position (`logits[:, -1, :]`),
   sample, and append.

Check your work:  uv run pfz check m36-e2
"""

import torch
from torch import nn


class CharTokenizer:
    def __init__(self, text: str) -> None:
        raise NotImplementedError("build the vocabulary")

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("write get_batch")


def sample_next(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    raise NotImplementedError("write sample_next")


def generate(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    block_size: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    raise NotImplementedError("write generate")
