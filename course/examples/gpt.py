"""A small GPT, trained on Python's own source code. Module 36 explains every part.

    uv run pfz data corpus                          # once: builds the training text
    uv run python course/examples/gpt.py            # train: roughly 5 to 15 minutes on an RTX 4060
    uv run python course/examples/gpt.py --sample   # write Python with the trained model
    uv run python course/examples/gpt.py --tiny     # a quick, small run that works on any CPU

The trained model is saved to data/runs/gpt.pt (or gpt-tiny.pt).
"""

import argparse
import math
import time
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from pfz import paths
from pfz.data import load_corpus


@dataclass
class Config:
    vocab_size: int = 96
    block_size: int = 256  # how many tokens the model can see at once (its context)
    d_model: int = 384  # the width of every token's vector
    n_heads: int = 6
    n_layers: int = 6
    dropout: float = 0.1


TINY = dict(block_size=64, d_model=64, n_heads=4, n_layers=2, dropout=0.0)


class CausalSelfAttention(nn.Module):
    """Exactly your m36-e1 layer, except that it calls PyTorch's fused attention, which on a
    GPU uses FlashAttention: the same maths, faster and with much less memory."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.n_heads, self.dropout = cfg.n_heads, cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        q, k, v = (z.view(b, t, self.n_heads, d // self.n_heads).transpose(1, 2) for z in (q, k, v))
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(out.transpose(1, 2).reshape(b, t, d))


class MLP(nn.Module):
    """Each token's private thinking step: widen to 4x, a nonlinearity, narrow back."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Attention (tokens exchange information), then an MLP (each token computes), each wrapped
    in a residual connection with layer normalization first."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(cfg.d_model), CausalSelfAttention(cfg)
        self.ln2, self.mlp = nn.LayerNorm(cfg.d_model), MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying: one matrix to read and write tokens
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        t = idx.shape[1]
        pos = torch.arange(t, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))  # (B, T, vocab): a score for every possible next token
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))
        return logits, loss


@torch.no_grad()
def generate(
    model: GPT, idx: torch.Tensor, new_tokens: int, temperature: float = 0.8, top_k: int | None = 40
) -> torch.Tensor:
    model.eval()
    for _ in range(new_tokens):
        logits = model(idx[:, -model.cfg.block_size :])[:, -1, :] / temperature
        if top_k:
            kth = torch.topk(logits, top_k).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        idx = torch.cat([idx, nxt], dim=1)
    return idx


def lr_at(step: int, max_steps: int, peak: float, warmup: int) -> float:
    """Warm up linearly, then follow a cosine curve down to a tenth of the peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tiny", action="store_true", help="a small model for a quick CPU run")
    parser.add_argument("--sample", action="store_true", help="generate text with a trained model")
    parser.add_argument("--prompt", default="def ")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    runs = paths.data_dir() / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    ckpt_path = runs / ("gpt-tiny.pt" if args.tiny else "gpt.pt")

    if args.sample:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = GPT(Config(**ckpt["config"])).to(device)
        model.load_state_dict(ckpt["model"])
        chars = ckpt["chars"]
        stoi = {c: i for i, c in enumerate(chars)}
        idx = torch.tensor([[stoi[c] for c in args.prompt]], device=device)
        out = generate(model, idx, new_tokens=600)
        print("".join(chars[i] for i in out[0].tolist()))
        return

    text = load_corpus()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split].to(device), data[split:].to(device)

    cfg = Config(vocab_size=len(chars), **(TINY if args.tiny else {}))
    steps = 300 if args.tiny and args.steps == 5000 else args.steps
    batch_size = 16 if args.tiny and args.batch_size == 64 else args.batch_size
    torch.manual_seed(0)
    model = GPT(cfg).to(device)
    print(
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
        f"{len(data) / 1e6:.1f}M characters of text, training on {device}"
    )

    def batch(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(0, len(source) - cfg.block_size - 1, (batch_size,), device=device)
        offsets = torch.arange(cfg.block_size, device=device)
        return source[starts[:, None] + offsets], source[starts[:, None] + offsets + 1]

    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    @torch.no_grad()
    def estimate(source: torch.Tensor, batches: int = 20) -> float:
        model.eval()
        total = 0.0
        for _ in range(batches):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                total += model(*batch(source))[1].item()
        model.train()
        return total / batches

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1
    )
    warmup = max(1, steps // 25)
    start = time.perf_counter()
    model.train()
    for step in range(steps + 1):
        if step % max(1, steps // 10) == 0:
            train_loss, val_loss = estimate(train_data), estimate(val_data)
            print(
                f"step {step:5d}  train loss {train_loss:.3f}  val loss {val_loss:.3f}  "
                f"({val_loss / math.log(2):.2f} bits per character, {time.perf_counter() - start:.0f} s)"
            )
        if step == steps:
            break
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, steps, args.lr, warmup)
        x, y = batch(train_data)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    torch.save({"model": model.state_dict(), "config": asdict(cfg), "chars": chars}, ckpt_path)
    print(f"saved {ckpt_path}\n\nA sample, starting from {args.prompt!r}:\n")
    idx = torch.tensor([[stoi[c] for c in args.prompt]], device=device)
    print("".join(chars[i] for i in generate(model, idx, new_tokens=400)[0].tolist()))


if __name__ == "__main__":
    main()
