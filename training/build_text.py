"""Build the text files that the computer-rendered lines take their words from.

    python training/build_text.py aozora wiki cc100

Reads   data/raw/cc100/ja.txt.xz; Aozora Bunko and Wikipedia come from Hugging Face.
Writes  data/text/<source>_sentences.txt and <source>_phrases.txt, one text per line, each with a small .npz index.
"""

import argparse
import gzip
import json
import lzma
import re
from pathlib import Path

import numpy as np
from common import DATA, RAW, dictionary, nfkc

TEXT = DATA / "text"
SENTENCES, PHRASES = 500_000, 200_000  # taken from Wikipedia and from CC-100; Aozora Bunko is used whole
SENTENCE_END = re.compile(r"(?<=[。！？!?])")

# Aozora Bunko markup
GAIJI_CODE = re.compile(r"※［＃[^］]*[Uu](?:nicode)?([0-9A-Fa-f]{4,5})[^］]*］")
GAIJI = re.compile(r"※［＃[^］]*］")
NOTE = re.compile(r"［＃[^］]*］")
RUBY = re.compile(r"｜?([^｜《》\s]+)《([^》]+)》")

# CC-100 filters
JUNK = re.compile(r"https?://|www\.|\.com|\.co\.jp|\.org|\.net|[\w.+-]+@[A-Za-z0-9-]+\.[A-Za-z]|[{}<>]"
                  r"|import |def |class |function |var |const |let |console\.|document\.|window\.")
JAPANESE = re.compile(r"[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")
PUNCTUATION = set("。、！？!?.,;:…―─ー「」『』（）()【】[]〈〉《》〔〕・/\\|～~＝=＋+＊*＃#＆&＠@")


def sentences(text):
    parts = (s.strip() for para in text.split("\n") for s in SENTENCE_END.split(para.strip()))
    return [s for s in parts if 3 <= len(s) <= 80]


def phrases(tagger, text):
    """Split a sentence after particles, auxiliary verbs and punctuation."""
    out, cur = [], ""
    for word in tagger(text):
        cur += word.surface
        if word.feature.pos1 in ("助詞", "助動詞", "記号") or word.surface in ("。", "、", "！", "？"):
            if 2 <= len(cur) <= 20:
                out.append(cur)
                cur = ""
        if len(cur) > 20:
            cur = ""
    return out + ([cur] if 2 <= len(cur) <= 20 else [])


def in_dictionary(text):
    return all(c in dictionary() or c.isspace() for c in text)


def aozora():
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("globis-university/aozorabunko-clean", "aozorabunko-dedupe-clean.jsonl.gz", repo_type="dataset")
    seen = set()
    for line in gzip.open(path, "rt", encoding="utf-8"):
        row = json.loads(line)
        if row["meta"]["作品ID"] in seen:
            continue
        seen.add(row["meta"]["作品ID"])
        t = RUBY.sub(r"\1", row["text"])
        t = GAIJI_CODE.sub(lambda m: chr(int(m.group(1), 16)), t)
        t = nfkc(NOTE.sub("", GAIJI.sub("", t))).replace("\r\n", "\n").replace("\r", "\n")
        yield re.sub(r"[ 　]{2,}", "　", t).strip()


def wiki():
    from datasets import load_dataset

    for row in load_dataset("wikimedia/wikipedia", "20231101.ja", split="train", streaming=True):
        t = nfkc(row["text"])
        if len(row["text"]) >= 100 and len(re.findall(r"[A-Za-z0-9\s.,;:\-_/\\]", t)) <= 0.3 * len(t):
            yield t


def cc100():
    with lzma.open(RAW / "cc100" / "ja.txt.xz", "rt", encoding="utf-8") as f:
        for line in f:
            t = nfkc(line).strip()
            solid = [c for c in t if not c.isspace()]
            if (5 <= len(t) <= 200 and not JUNK.search(t)
                    and sum(bool(JAPANESE.match(c)) for c in solid) >= 0.7 * len(solid)
                    and sum(c in PUNCTUATION for c in t) <= 0.2 * len(t) and in_dictionary(t)):
                yield t


def write_index(path: Path):
    """Store where each line starts, and which lines hold ASCII letters or digits, for fast random access."""
    data = np.fromfile(path, np.uint8)
    ends = np.flatnonzero(data == 10)
    starts = np.concatenate([[0], ends[:-1] + 1])
    alnum = ((data >= 48) & (data <= 57)) | ((data >= 65) & (data <= 90)) | ((data >= 97) & (data <= 122))
    lines = np.unique(np.searchsorted(ends, np.flatnonzero(alnum)))
    np.savez(path.with_suffix(".npz"), starts=starts, ends=ends, alnum=lines)


def build(source):
    import fugashi

    tagger = fugashi.Tagger()
    whole = source == "aozora"
    limit_s, limit_p = (float("inf"), float("inf")) if whole else (SENTENCES, PHRASES)
    n_s = n_p = 0
    TEXT.mkdir(parents=True, exist_ok=True)
    p_s, p_p = TEXT / f"{source}_sentences.txt", TEXT / f"{source}_phrases.txt"
    with open(p_s, "w", encoding="utf-8") as fs, open(p_p, "w", encoding="utf-8") as fp:
        for text in {"aozora": aozora, "wiki": wiki, "cc100": cc100}[source]():
            sents = sentences(text)
            for s in sents:
                if n_s < limit_s and (whole or in_dictionary(s)):
                    fs.write(re.sub(r"\s+", " ", s) + "\n")
                    n_s += 1
            for s in sents[:50]:
                if n_p >= limit_p:
                    break
                for p in phrases(tagger, s):
                    if n_p < limit_p and (whole or in_dictionary(p)):
                        fp.write(re.sub(r"\s+", " ", p) + "\n")
                        n_p += 1
            if n_s >= limit_s and n_p >= limit_p:
                break
    write_index(p_s)
    write_index(p_p)
    print(f"{source}: {n_s:,} sentences, {n_p:,} phrases")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", choices=("aozora", "wiki", "cc100"))
    for name in ap.parse_args().sources:
        build(name)
