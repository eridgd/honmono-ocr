"""Paths, label rules and small helpers shared by the data scripts. Run every script from the repository root."""

import csv
import hashlib
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

DATA = Path("data")
RAW = DATA / "raw"
LISTS = DATA / "lists"
ASSETS = Path(__file__).resolve().parent / "assets"
DICTIONARY = Path(__file__).resolve().parents[1] / "honmono_ocr" / "jp_dict.txt"

HEIGHT = 48  # every line image is 48 px high
MAX_TRAIN_WIDTH = 960  # wider lines are squeezed to this width in training

_ELLIPSES = {"…": "\ue000", "‥": "\ue001"}
_DOTS = re.compile(r"\.{2,}")


def nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def normalize_label(text: str) -> str:
    """NFKC, but … and ‥ stay single characters (plain NFKC turns them into full stops)."""
    for ch, mark in _ELLIPSES.items():
        text = text.replace(ch, mark)
    text = nfkc(text)
    for ch, mark in _ELLIPSES.items():
        text = text.replace(mark, ch)
    return text


def restore_ellipsis(text: str) -> str:
    """Turn runs of two or more full stops back into … and ‥."""

    def run(m):
        n = len(m.group())
        return "…" * (n // 3) + ("", ".", "‥")[n % 3]

    return _DOTS.sub(run, text)


@lru_cache(maxsize=1)
def dictionary() -> frozenset:
    return frozenset(c for c in DICTIONARY.read_text(encoding="utf-8").split("\n") if c)


@lru_cache(maxsize=1)
def test_books() -> frozenset:
    """NDL ids of the 380 books in the test set."""
    return frozenset((ASSETS / "test_books.txt").read_text().split())


@lru_cache(maxsize=1)
def char_table() -> dict:
    """assets/chars.tsv: character -> {column: int}."""
    with open(ASSETS / "chars.tsv", encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        return {r.pop("char"): {k: int(v) for k, v in r.items()} for r in rows}


def bucket(key: str) -> int:
    """Stable number from 0 to 999 for a page name."""
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000


def is_val_page(page: str) -> bool:
    """10% of pages are held out of training."""
    return bucket(page) < 100


def write_list(name: str, rows: list) -> None:
    """Rows are (image path, label, width). The trainer reads: path, label, width, height, separated by tabs."""
    LISTS.mkdir(parents=True, exist_ok=True)
    with open(LISTS / f"{name}.txt", "w", encoding="utf-8") as f:
        for path, label, width in rows:
            f.write(f"{path}\t{label}\t{width}\t{HEIGHT}\n")
    print(f"{name:24} {len(rows):>8,} lines")


def read_list(name: str) -> list:
    with open(LISTS / f"{name}.txt", encoding="utf-8") as f:
        return [(p, t, int(w)) for p, t, w, _ in (line.rstrip("\n").split("\t") for line in f)]
