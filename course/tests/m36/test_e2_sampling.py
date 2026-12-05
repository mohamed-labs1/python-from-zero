import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from pfz.testing import load

ex = load("m36.e2_sampling")
TEXT = "def add(a, b):\n    return a + b\n"


def test_the_vocabulary_is_the_sorted_characters():
    tok = ex.CharTokenizer(TEXT)
    assert tok.chars == sorted(set(TEXT))
    assert tok.vocab_size == len(set(TEXT))


def test_encode_then_decode_gives_the_text_back():
    tok = ex.CharTokenizer(TEXT)
    ids = tok.encode("return a")
    assert all(isinstance(i, int) for i in ids)
    assert ids[0] == tok.chars.index("r")
    assert tok.decode(ids) == "return a"


def test_unknown_characters_are_rejected():
    with pytest.raises(ValueError):
        ex.CharTokenizer(TEXT).encode("print('x')")


def test_get_batch_shapes_and_the_one_step_shift():
    data = torch.arange(100)
    x, y = ex.get_batch(
        data, block_size=8, batch_size=5, generator=torch.Generator().manual_seed(0)
    )
    assert x.shape == (5, 8) and y.shape == (5, 8)
    for row_x, row_y in zip(x, y):
        start = int(row_x[0])
        assert torch.equal(row_x, torch.arange(start, start + 8)), (
            "each row must be a window of the data"
        )
        assert torch.equal(row_y, row_x + 1), "y must be x shifted one token on"


def test_get_batch_stays_inside_the_data():
    data = torch.arange(20)
    for seed in range(50):
        x, y = ex.get_batch(
            data, block_size=10, batch_size=4, generator=torch.Generator().manual_seed(seed)
        )
        assert int(y.max()) <= 19


def test_get_batch_is_random_but_repeatable():
    data = torch.arange(1000)
    a = ex.get_batch(data, 16, 8, torch.Generator().manual_seed(1))[0]
    b = ex.get_batch(data, 16, 8, torch.Generator().manual_seed(1))[0]
    c = ex.get_batch(data, 16, 8, torch.Generator().manual_seed(2))[0]
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert len({int(r[0]) for r in a}) > 1, "rows should start at different places"


LOGITS = torch.log(torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]]))


def test_temperature_zero_is_greedy():
    out = ex.sample_next(LOGITS, temperature=0)
    assert out.dtype == torch.int64 and out.tolist() == [0, 2]


def test_sampling_follows_the_probabilities():
    g = torch.Generator().manual_seed(0)
    draws = ex.sample_next(LOGITS.repeat(4000, 1), generator=g).view(4000, 2)
    for row, probs in enumerate([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]]):
        freq = torch.bincount(draws[:, row], minlength=3).float() / 4000
        assert torch.allclose(freq, torch.tensor(probs), atol=0.03), freq


def test_top_k_never_picks_outside_the_top_k():
    g = torch.Generator().manual_seed(1)
    logits = torch.tensor([[1.0, 5.0, 2.0, 4.0, 3.0]])
    picks = set(
        ex.sample_next(logits.repeat(500, 1), temperature=2.0, top_k=2, generator=g).tolist()
    )
    assert picks == {1, 3}


def test_higher_temperature_is_more_random():
    g = torch.Generator().manual_seed(2)

    def spread(t):
        draws = ex.sample_next(LOGITS[:1].repeat(3000, 1), temperature=t, generator=g)
        p = torch.bincount(draws.flatten(), minlength=3).float() / 3000
        return -sum(float(q) * math.log(float(q)) for q in p if q > 0)

    assert spread(0.5) < spread(1.0) < spread(2.0)


class CountingModel(nn.Module):
    """A fake language model: always predicts the next number, modulo the vocabulary."""

    def __init__(self, vocab=10, block_size=4):
        super().__init__()
        self.vocab, self.block_size = vocab, block_size
        self.dummy = nn.Linear(1, 1)

    def forward(self, idx):
        assert idx.shape[1] <= self.block_size, "give the model at most block_size tokens"
        assert not torch.is_grad_enabled(), "generate without gradients: use @torch.no_grad()"
        assert not self.training, "call model.eval() before generating"
        return F.one_hot((idx + 1) % self.vocab, self.vocab).float() * 10


def test_generate_extends_every_sequence():
    model = CountingModel()
    out = ex.generate(
        model, torch.tensor([[0], [5]]), max_new_tokens=6, block_size=4, temperature=0
    )
    assert out.tolist() == [[0, 1, 2, 3, 4, 5, 6], [5, 6, 7, 8, 9, 0, 1]]


def test_generate_keeps_the_prompt():
    out = ex.generate(
        CountingModel(), torch.tensor([[3, 4]]), max_new_tokens=2, block_size=4, temperature=0
    )
    assert out[0, :2].tolist() == [3, 4] and out.shape == (1, 4)
