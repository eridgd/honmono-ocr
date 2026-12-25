"""Draw the computer-rendered training lines.

    python training/build_synthetic.py [--workers 12] [--scale 1.0] [--only game_dialogue ...]

Needs data/text/ (build_text.py), data/fonts/ (assets/fonts.csv) and data/raw/ (backgrounds). Writes one list per kind
to data/lists/. `--scale 0.001` makes a small sample. The same arguments give the same lines again.
"""

import argparse
import csv
import os
import random
import shutil
import sys
import zlib
from functools import lru_cache
from multiprocessing import Pool

import cv2
import numpy as np
from common import ASSETS, DATA, HEIGHT, MAX_TRAIN_WIDTH, char_table, dictionary, restore_ellipsis, write_list
from degrade import degrade
from render import can_draw_vertically, draw_line, ellipsis_on_baseline
from style import book_style, dialogue_style

OUT, TEXT, FONTS = DATA / "synthetic", DATA / "text", DATA / "fonts"
SEED = 2026
JOB_LINES = 500
SOURCES = ("aozora", "wiki", "cc100")
MIX = (0.35, 0.35, 0.30)  # shares of the three text sources where a kind of line uses all of them

# Lines per kind and text source. "unseen" lines hold a character that is (almost) absent from the real
# training lines (assets/chars.tsv, column unseen_in_scans); "common" lines hold none.
BOOK_LINES = {
    ("book_flat", "unseen"): (6170, 4766, 3117),
    ("book_flat", "common"): (21316, 21590, 9288),
    ("book_background", "unseen"): (3230, 2411, 0),
    ("book_background", "common"): (11159, 11468, 0),
    ("rare_kanji", "any"): (13359, 1155, 159),
}
DIALOGUE_LINES = 100_000
PUNCTUATION_LINES = 15_000
# The number of kanji drill lines is the sum of the drill_images column of assets/chars.tsv: 19,286.

BOOK_FONTS = {"mincho": 0.30, "gothic": 0.25, "display": 0.15, "other": 0.12, "brush": 0.10, "handwriting": 0.08}
DIALOGUE_FONTS = {"gothic": 0.5, "mincho": 0.3, "display": 0.05, "other": 0.05, "brush": 0.05, "handwriting": 0.05}

LOOKALIKES = ["日目", "未末", "土士", "口ロ", "人入", "力カ", "夕タ", "工エ", "二ニ", "大犬",
              "千干", "王玉", "矢失", "天夫", "牛午", "白自", "由田", "木本", "石右", "左在"]
QUOTES = {"「": "」", "『": "』", "（": "）", "“": "”"}
OPENING = set("「『（(【“〈《")
FINAL_MARKS = ["。", "、", "！", "？", "」", "』", "）", ")", ".", ","]
MIDDLE_MARKS = ["、", "・", "：", "―", "」", "）", ",", "."]
ALL_MARKS = set(FINAL_MARKS) | set(MIDDLE_MARKS) | set("「『（【〔［《〈") | set(".,!?:;()[]<>\"'`-")

rand = np.random.random
randint = np.random.randint


def pick(items):
    return items[randint(len(items))]


# ---- text ----------------------------------------------------------------------------------------------------------


class TextFile:
    """Random access to one file of data/text/."""

    def __init__(self, name):
        self.data = np.memmap(TEXT / f"{name}.txt", np.uint8, "r")
        index = np.load(TEXT / f"{name}.npz")
        self.starts, self.ends, self.alnum = index["starts"], index["ends"], index["alnum"]

    def line(self, i):
        return bytes(self.data[self.starts[i]:self.ends[i]]).decode("utf-8")

    def random(self):
        return self.line(randint(len(self.starts)))

    def sample(self, n):
        n = min(n, len(self.starts))
        return [self.line(i) for i in np.random.choice(len(self.starts), n, replace=False)]


@lru_cache(maxsize=None)
def text_file(source, kind):
    return TextFile(f"{source}_{kind}")


def fix_dots(text):
    """The text files hold … as full stops. Bring it back in 85% of the lines."""
    return restore_ellipsis(text) if rand() < 0.85 else text


@lru_cache(maxsize=None)
def chars_with(column):
    return [c for c, row in char_table().items() if row[column]]


def number_text():
    kind = randint(8)
    return [
        lambda: str(randint(1, 500)),
        lambda: str(randint(1800, 2030)),
        lambda: f"{randint(1, 13)}/{randint(1, 29)}",
        lambda: f"{randint(1, 1000):,}",
        lambda: str(np.random.choice(["OK", "No.", "pH", "TV", "CD", "DNA", "ABC", "vs"])),
        lambda: f"第{randint(1, 30)}章",
        lambda: f"{randint(100, 999)}-{randint(1000, 9999)}",
        lambda: "".join(str(randint(0, 10)) for _ in range(randint(2, 6))),
    ][kind]()


def mixed_characters(sentences, special, p, low, high):
    """Random characters from the text, with a share p from `special`."""
    return "".join(pick(special) if rand() < p else pick(sentences.random()) for _ in range(randint(low, high)))


def book_text(source):
    sentences, phrases = text_file(source, "sentences"), text_file(source, "phrases")
    kind = np.random.choice(["sentence", "phrase", "rare", "lookalike", "with_number", "number"],
                            p=[0.62, 0.13, 0.08, 0.05, 0.07, 0.05])
    if kind == "sentence":
        return sentences.random()
    if kind == "phrase":
        return phrases.random()
    if kind == "rare":
        return mixed_characters(sentences, chars_with("rare_in_aozora"), 0.5, 3, 15)
    if kind == "lookalike":
        return mixed_characters(sentences, pick(LOOKALIKES), 0.4, 3, 12)
    if kind == "with_number":
        f = sentences if rand() < len(sentences.alnum) / (len(sentences.alnum) + len(phrases.alnum)) else phrases
        return f.line(pick(f.alnum))
    return number_text()


def add_ellipsis(text):
    dots = str(np.random.choice(["…", "……", "………"], p=[0.45, 0.47, 0.08]))
    where = np.random.choice(["start", "end", "middle"], p=[0.35, 0.45, 0.20])
    if where == "start":
        k = 1 if text[:1] in OPENING else 0
    elif where == "end":
        k = len(text.rstrip("」』）)】”。"))
    else:
        commas = [i + 1 for i, c in enumerate(text[:-1]) if c in "、,"]
        k = pick(commas) if commas else randint(1, max(2, len(text)))
    return text[:k] + dots + text[k:]


def dialogue_text():
    """Return (text, is a speaker name)."""
    source = SOURCES[np.random.choice(3, p=MIX)]
    if rand() < 0.05:
        name = text_file(source, "phrases").random().strip()[:randint(2, 9)].strip()
        return (f"【{name}】" if rand() < 0.5 else name), True
    text = fix_dots(text_file(source, "sentences").random().strip())
    if text and text[0] not in OPENING and not set(text) & set("「」『』") and rand() < 0.35:
        text = f"「{text}」"
    window = randint(6, 29)  # a line of a text box can start and end anywhere in a sentence
    if len(text) > window:
        start = randint(0, len(text) - window + 1)
        text = text[start:start + window]
    text = text.strip()
    return (add_ellipsis(text) if rand() < 0.20 else text), False


def kanji_contexts():
    """For every drilled kanji, up to 40 sentences or phrases that hold it."""
    wanted = {c: [] for c in chars_with("drill_images")}
    np.random.seed(SEED)
    for kind in ("sentences", "phrases"):
        for source in SOURCES:
            for text in text_file(source, kind).sample(200_000):
                if len(text) >= 3:
                    for c in wanted.keys() & set(text):
                        if len(wanted[c]) < 40:
                            wanted[c].append(text)
    return wanted


def kanji_text(target, contexts):
    if contexts and rand() < 0.8:  # 3 to 7 characters cut from a real sentence
        s = pick(contexts)
        i = pick([i for i, c in enumerate(s) if c == target])
        n = min(randint(3, 8), len(s))
        start = randint(max(0, i - n + 1), min(i, len(s) - n) + 1)
        return fix_dots(s[start:start + n])
    chars = [pick(chars_with("frequent")) for _ in range(randint(2, 7))]
    chars[randint(len(chars))] = target
    if rand() < 0.2:
        chars.insert(randint(len(chars) + 1), target)
    return "".join(chars)


def fragments():
    """5,000 pieces of 2 to 6 characters without punctuation."""
    np.random.seed(SEED + 1)
    out = set()
    while len(out) < 5000:
        s, n = text_file(pick(SOURCES), "phrases").random(), randint(2, 7)
        if n <= len(s):
            start = randint(len(s) - n + 1)
            piece = s[start:start + n]
            if not any(c in ALL_MARKS or c.isspace() or c not in dictionary() for c in piece):
                out.add(piece)
    return sorted(out)


def punctuation_text(bank):
    kind = np.random.choice(["none", "final", "middle", "both"], p=[0.35, 0.35, 0.15, 0.15])
    middle = pick(MIDDLE_MARKS) if kind in ("middle", "both") else ""
    final = pick(FINAL_MARKS) if kind in ("final", "both") else ""
    return pick(bank) + middle + pick(bank) + final


# ---- fonts ---------------------------------------------------------------------------------------------------------


def supported_chars(path):
    """Characters of the dictionary that the font can draw. Some fonts map a character to an empty glyph."""
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.ttLib import TTFont

    font = TTFont(path, fontNumber=0)
    cmap, glyphs = font.getBestCmap(), font.getGlyphSet()
    out = set()
    for c in dictionary():
        if ord(c) in cmap:
            if "glyf" in font:
                drawn = font["glyf"][cmap[ord(c)]].numberOfContours != 0
            else:
                pen = BoundsPen(glyphs)
                glyphs[cmap[ord(c)]].draw(pen)
                drawn = pen.bounds is not None
            if drawn:
                out.add(c)
    return out


FONT_FILES = {}  # category -> paths
FONT_CHARS = {}  # path -> characters


def load_fonts(pool):
    with open(ASSETS / "fonts.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    missing = [r["file"] for r in rows if not (FONTS / r["file"]).exists()]
    if missing:
        print(f"{len(missing)} fonts are missing and will not be used: {', '.join(missing)}")
    for r in rows:
        if r["file"] not in missing:
            FONT_FILES.setdefault(r["category"], []).append(str(FONTS / r["file"]))
    paths = [p for group in FONT_FILES.values() for p in group]
    FONT_CHARS.update(zip(paths, pool.map(supported_chars, paths, chunksize=1)))


def usable_font(path, text, vertical):
    if vertical and not can_draw_vertically(path, text):
        return False
    return not (("…" in text or "‥" in text) and ellipsis_on_baseline(path))


def font_by_category(text, vertical, weights):
    names = [c for c in weights if c in FONT_FILES]
    p = np.array([weights[c] for c in names])
    for _ in range(5):
        options = [f for f in FONT_FILES[np.random.choice(names, p=p / p.sum())] if usable_font(f, text, vertical)]
        if options:
            return pick(options)
    return None


def font_with_all(text, vertical):
    """Any font that has every character of the text."""
    options = [f for f, chars in FONT_CHARS.items()
               if all(c in chars or c.isspace() for c in text) and usable_font(f, text, vertical)]
    return pick(options) if options else None


def keep_supported(text, font):
    chars = FONT_CHARS[font]
    return "".join(c for c in text if c in chars or c == " ")


# ---- images --------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def tagger():
    import fugashi

    return fugashi.Tagger()


def add_ruby(text, p):
    """Small readings above some of the kanji words. They are drawn but are not part of the label."""
    out = ""
    for word in tagger()(text):
        s = word.surface
        reading = word.feature.kana
        out += word.white_space
        if reading and any("一" <= c <= "鿿" or "㐀" <= c <= "䶿" for c in s) and rand() < p:
            out += f"<ruby>{s}<rt>{reading}</rt></ruby>"
        elif s.isascii() and len(s) <= 3 and rand() < 0.5:
            out += f"<small>{s}</small>"
        else:
            out += s
    return out


def split_lines(text):
    if len(text) <= 15:
        return [text]
    n = max(2, min(5, len(text) // 15 + 1))
    size = len(text) // n
    return [text[i * size:(i + 1) * size] for i in range(n - 1)] + [text[(n - 1) * size:]]


def pixel_scale(img, size):
    """Shrink the line to a text height of 11 to 18 px and enlarge it again, like text from a low-resolution screen."""
    h, w = img.shape[:2]
    low, nearest = randint(11, 19), rand() < 0.5
    if low >= size:
        return img, 0
    f = low / size
    small = cv2.resize(img, (max(4, round(w * f)), max(4, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR), low


def finish(img, text, max_width):
    """Resize to height 48. None if the line is too wide, too narrow or hard to see."""
    w = int(img.shape[1] * HEIGHT / img.shape[0])
    if w < 10 or w > max_width * 1.3:
        return None
    img = cv2.resize(img, (min(w, max_width), HEIGHT), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if np.abs(cv2.Sobel(grey, cv2.CV_64F, 1, 0, ksize=3)).mean() < 12 or img.shape[1] < max(48, len(text) * 10):
        return None
    rows = (np.abs(grey.astype(int) - int(np.median(grey))) > 30).any(1)
    return img if rows.sum() >= 20 else None


def low_contrast(img):
    return img is None or np.ptp(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) < 40


def book_image(text, font, vertical, backgrounds=None):
    block = not vertical and rand() < 0.15
    ruby = 0 if vertical or block else np.random.choice([0, 0.4, 0.8], p=[0.70, 0.20, 0.10])
    style = book_style(colored=rand() < 0.40, backgrounds=backgrounds is not None, block=block)
    img = draw_line(text, font, style, vertical, markup=add_ruby(text, ruby) if ruby else None,
                    lines=split_lines(text) if block else None, backgrounds=backgrounds)
    if low_contrast(img):
        return None
    if backgrounds is not None:
        p = [0.30, 0.45, 0.20, 0.05]
    elif style.get("effect"):
        p = [0.20, 0.40, 0.30, 0.10]
    else:
        p = [0.15, 0.30, 0.35, 0.20]
    level = np.random.choice(["none", "light", "medium", "heavy"], p=p)
    return finish(degrade(img, level), text, 480)


def dialogue_image(text, font, is_name):
    style = dialogue_style()
    ruby = rand() < 0.10 and style["size"] >= 16 and not is_name
    img = draw_line(text, font, style, markup=add_ruby(text, 0.4) if ruby else None)
    if low_contrast(img):
        return None
    low = 0
    if rand() < 0.35:
        img, low = pixel_scale(img, style["size"])
    level = np.random.choice(["none", "light", "screen"], p=[0.30, 0.45, 0.25])
    if level == "screen" and (low or style["size"]) < 20:
        level = "light"  # small text would become unreadable
    return finish(degrade(img, level), text, MAX_TRAIN_WIDTH)


# ---- one line of each kind: (image, label, vertical) or None ------------------------------------------------------


def book_line(source, wanted, backgrounds=None):
    text = fix_dots(book_text(source))[:40]
    vertical = rand() < 0.5
    if vertical:
        text = text[:22]
        if text and text[0] in QUOTES and rand() < 0.7:  # leave out an opening quote and its partner
            text = text[1:].removesuffix(QUOTES[text[0]])
    font = font_by_category(text, vertical, BOOK_FONTS) if text.strip() else None
    if font is None:
        return None
    text = keep_supported(text, font).strip()
    if len(text) < 2:
        return None
    unseen = any(char_table().get(c, {}).get("unseen_in_scans") for c in text)
    if wanted != "any" and unseen != (wanted == "unseen"):
        return None
    if wanted == "any":  # rare_kanji: the more rare kanji a line holds, the more likely it is kept
        rare = sum(char_table().get(c, {}).get("rare_in_synthetic", 0) for c in set(text))
        if rand() >= min(3, rare) / 3:
            return None
    return book_image(text, font, vertical, backgrounds), text, vertical


def dialogue_line():
    text, is_name = dialogue_text()
    font = font_by_category(text, False, DIALOGUE_FONTS) if len(text) >= 2 else None
    if font is None:
        return None
    text = keep_supported(text, font).strip()
    return (dialogue_image(text, font, is_name), text, False) if len(text) >= 2 else None


def drill_line(text):
    vertical = rand() < 0.5
    font = font_with_all(text, vertical) if all(c in dictionary() or c == " " for c in text) else None
    return (book_image(text, font, vertical), text, vertical) if font else None


# ---- jobs -----------------------------------------------------------------------------------------------------------


def make_jobs(scale):
    jobs = []

    def split(kind, args, items):
        for k in range(0, len(items), JOB_LINES):
            name = "_".join([kind, *args, f"{k // JOB_LINES:03d}"])
            jobs.append((name, kind, args, items[k:k + JOB_LINES]))

    def count(n):
        return [None] * round(n * scale)

    for (kind, wanted), numbers in BOOK_LINES.items():
        for source, n in zip(SOURCES, numbers):
            split(kind, (source, wanted), count(n))
    split("game_dialogue", (), count(DIALOGUE_LINES))
    split("punctuation_drill", (), count(PUNCTUATION_LINES))
    targets = [c for c, row in char_table().items() for _ in range(row["drill_images"])]
    targets = random.Random(SEED).sample(targets, round(len(targets) * scale))
    split("kanji_drill", (), targets)
    return jobs


def run(job):
    name, kind, args, items, extra = job
    seed = zlib.crc32(f"{SEED}/{name}".encode())
    np.random.seed(seed)
    backgrounds = None
    if kind == "book_background":
        from backgrounds import Backgrounds

        backgrounds = Backgrounds(seed)
    rows = []
    for i, target in enumerate(items):
        for _ in range(100_000 if target is None else 200):
            if kind == "game_dialogue":
                line = dialogue_line()
            elif kind == "punctuation_drill":
                line = drill_line(punctuation_text(extra))
            elif kind == "kanji_drill":
                line = drill_line(kanji_text(target, extra[target]))
            else:
                line = book_line(*args, backgrounds)
            if line and line[0] is not None:
                img, text, vertical = line
                folder = OUT / kind / ("vertical" if vertical else "horizontal") / name
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"{i:03d}.jpg"
                cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append((str(path), text, img.shape[1]))
                break
    return kind, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count()))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--only", nargs="*", help="kinds of line to make (default: all)")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    jobs = [j for j in make_jobs(a.scale) if not a.only or j[1] in a.only]
    kinds = {j[1] for j in jobs}
    contexts = kanji_contexts() if "kanji_drill" in kinds else {}
    bank = fragments() if "punctuation_drill" in kinds else []
    with Pool(a.workers) as pool:
        load_fonts(pool)  # before the next pool starts, so that its workers inherit the result
    for kind in kinds:
        shutil.rmtree(OUT / kind, ignore_errors=True)
    full = []
    for name, kind, args, items in jobs:
        extra = bank
        if kind == "kanji_drill":
            extra = {c: contexts[c] for c in set(items)}
        full.append((name, kind, args, items, extra))
    rows = {k: [] for k in sorted(kinds)}
    with Pool(a.workers) as pool:
        for kind, part in pool.imap(run, full):
            rows[kind] += part
    for kind, lines in rows.items():
        write_list(kind, lines)
        wanted = sum(len(items) for _, k, _, items in jobs if k == kind)
        if len(lines) < wanted:
            print(f"  {wanted - len(lines):,} of {wanted:,} {kind} lines couldn't be made. Are fonts missing?", file=sys.stderr)


if __name__ == "__main__":
    main()
