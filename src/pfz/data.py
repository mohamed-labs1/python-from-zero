"""Datasets for Part 4: bundled digits, downloaded Fashion-MNIST, and a corpus built on your machine."""

from __future__ import annotations

import gzip
import hashlib
import sys
import sysconfig
import urllib.request
from functools import cache
from pathlib import Path

import numpy as np

from pfz import paths

# ---------- 8 x 8 handwritten digits (the dataset from Modules 26 and 27) ----------

DIGITS_FILE = Path(__file__).with_name("_data") / "digits.npz"


@cache
def load_digits() -> tuple[np.ndarray, np.ndarray]:
    """All 1,797 digit images as (images, labels): images are (1797, 64) with values 0 to 16."""
    with np.load(DIGITS_FILE) as f:
        return f["images"].copy(), f["labels"].copy()


def digits_split(test_size: int = 360, seed: int = 0) -> tuple[np.ndarray, ...]:
    """X_train, X_test, y_train, y_test with pixels scaled to 0..1, split the same way every time."""
    X, y = load_digits()
    order = np.random.default_rng(seed).permutation(len(X))
    X = (X[order] / 16.0).astype(np.float32)
    y = y[order].astype(np.int64)
    return X[test_size:], X[:test_size], y[test_size:], y[:test_size]


# ---------- Fashion-MNIST: 70,000 photos of clothes, 28 x 28 pixels ----------

FASHION_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
_FASHION = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
_MIRRORS = [
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
]


def fashion_dir() -> Path:
    return paths.downloads() / "fashion-mnist"


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def download_fashion(quiet: bool = False) -> Path:
    """Download the four Fashion-MNIST files (about 30 MB) once, checking each one."""
    folder = fashion_dir()
    folder.mkdir(parents=True, exist_ok=True)
    for name, md5 in _FASHION.items():
        dest = folder / name
        if dest.exists() and _md5(dest) == md5:
            continue
        for base in _MIRRORS:
            if not quiet:
                print(f"  downloading {name} from {base.split('/')[2]} ...", flush=True)
            try:
                tmp = dest.with_suffix(".part")
                with urllib.request.urlopen(base + name, timeout=60) as r, open(tmp, "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                if _md5(tmp) == md5:
                    tmp.replace(dest)
                    break
                tmp.unlink()
                print(f"  {name} from {base} was damaged; trying another copy", file=sys.stderr)
            except OSError as e:
                print(f"  could not download from {base}: {e}", file=sys.stderr)
        else:
            raise RuntimeError(
                f"Could not download {name}. Check your internet connection and try again."
            )
    return folder


def _read_idx(path: Path) -> np.ndarray:
    """Read the IDX format: a magic number, the sizes of each dimension, then raw bytes."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


@cache
def _fashion(split: str) -> tuple[np.ndarray, np.ndarray]:
    folder = download_fashion(quiet=True)
    prefix = "train" if split == "train" else "t10k"
    images = _read_idx(folder / f"{prefix}-images-idx3-ubyte.gz")
    labels = _read_idx(folder / f"{prefix}-labels-idx1-ubyte.gz")
    return images, labels


def load_fashion_mnist(split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    """(images, labels) for split "train" (60,000) or "test" (10,000). Images are uint8 (N, 28, 28).

    Downloads the dataset the first time. Each call returns fresh copies you may change freely.
    """
    if split not in ("train", "test"):
        raise ValueError('split must be "train" or "test"')
    images, labels = _fashion(split)
    return images.copy(), labels.copy()


# ---------- A text corpus: Python's own standard library, from your machine ----------

CORPUS_SKIP = {
    "test",
    "tests",
    "idlelib",
    "lib2to3",
    "turtledemo",
    "site-packages",
    "ensurepip",
    "pydoc_data",
    "__pycache__",
    "encodings",
}


def corpus_file() -> Path:
    return paths.data_dir() / "corpus" / "python_stdlib.txt"


def build_corpus(max_mb: float = 8.0, quiet: bool = False) -> Path:
    """Join the standard library's .py files into one text file for training a language model.

    The files are already on your computer (they came with Python), so nothing is downloaded.
    Characters outside plain ASCII are replaced with "?" to keep the vocabulary small.
    """
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    files = sorted(
        p
        for p in stdlib.rglob("*.py")
        if not (set(p.relative_to(stdlib).parts[:-1]) & CORPUS_SKIP)
        and not p.name.startswith("test_")
    )
    out, total, limit = [], 0, int(max_mb * 1_000_000)
    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        text = text.replace("\r\n", "\n").replace("\t", "    ")
        text = "".join(ch if ch == "\n" or 32 <= ord(ch) < 127 else "?" for ch in text)
        piece = f"# file: {p.relative_to(stdlib).as_posix()}\n{text.strip()}\n\n"
        if total + len(piece) > limit:
            break
        out.append(piece)
        total += len(piece)
    dest = corpus_file()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(out), encoding="ascii", newline="\n")
    if not quiet:
        print(f"  wrote {total / 1e6:.1f} MB from {len(out)} files to {dest}")
    return dest


def load_corpus() -> str:
    f = corpus_file()
    if not f.exists():
        build_corpus(quiet=True)
    return f.read_text(encoding="ascii")
