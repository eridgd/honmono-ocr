"""Build the lines with something at their edge, so that the model learns to ignore cut-off neighbours.

    python training/build_edges.py [--workers 12] [--scale 1.0]

Run after build_real.py and build_synthetic.py. A narrow strip is cut from an NDL page just outside a text line: a
printed rule, a neighbouring line, ruby, punctuation or a speck. It is attached to the same side of another line. The
label does not change. Writes data/lists/edge.txt with 17,000 lines:
  7,650  a rule across the start or the end of the line
  4,250  a neighbour, ruby, punctuation or a rule along the top or the bottom
    850  a speck
  4,250  lines whose own first or last character looks like a rule or lies at the edge (一 ー 「 。 ...): half are
         unchanged copies, half get a strip on another side
Strips come from training pages only, never from a test book.

Sides, in the stored horizontal strips: S start, E end, T top, B bottom. For vertical text S is the top of the column.
"""

import argparse
import json
import os
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from build_real import PART1, PART2
from common import DATA, HEIGHT, MAX_TRAIN_WIDTH, is_val_page, read_list, test_books, write_list

OUT = DATA / "synthetic" / "edge"
SEED = 2026
RULES, BANDS, SPECKS, KEEP = 7650, 4250, 850, 4250
DEPTH = 24  # px cut outside the line, at line height 48
MAX_DIST = 6  # px between the line and the thing next to it
GAP = 2  # px of paper that must stay between a strip and the text
LINES_PER_PAGE = 16  # taken from one page of Part 1
EDGE_CHARS = set("一ー-―「」『』、。ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ")
BAND_KINDS = (["neighbour", "punctuation", "ruby", "side_rule"], [0.45, 0.25, 0.20, 0.10])

# What a page pixel belongs to
FREE, LINE, RUBY, PUNCTUATION, BLOCK, SELF = range(6)


@dataclass
class Strip:
    pixels: np.ndarray
    side: str
    vertical: bool
    paper: float
    ink: float
    near: int  # px from the line to the nearest dark pixel
    kinds: dict  # kind -> (distance, thickness)


# ---- cutting strips from pages -------------------------------------------------------------------------------------


def read_part2(xml_path):
    book = xml_path.parent.parent.name
    root = ET.parse(xml_path).getroot()
    ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""

    def box(e):
        return tuple(int(e.get(k, 0)) for k in ("X", "Y", "WIDTH", "HEIGHT"))

    for page in root.iter(f"{ns}PAGE"):
        name = page.get("IMAGENAME", "")
        if not name or is_val_page(f"{book}_{Path(name).stem}"):
            continue
        lines, marks = [], []
        for e in page.iter(f"{ns}LINE"):
            b, d = box(e), e.get("DIRECTION", "")
            if b[2] > 0 and b[3] > 0:
                lines.append((b, d == "縦" or (d != "横" and b[3] > b[2])))
                marks += [box(c) for c in e.iter(f"{ns}CHAR") if c.get("MOJI", "") in set("、。，．「」『』")]
        blocks = [(box(e), RUBY if e.get("TYPE") == "ルビ" else BLOCK) for e in page.iter(f"{ns}BLOCK")]
        yield xml_path.parent.parent / "img" / name, lines, marks, blocks


def read_part1(json_path):
    def box(q):
        xs, ys = [q[f"x{i}"] for i in range(1, 5)], [q[f"y{i}"] for i in range(1, 5)]
        return int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys))

    d = json.loads(json_path.read_text(encoding="utf-8"))
    lines = [(box(b["quad"]), b.get("orientation") == "vertical") for b in d.get("boxes", []) if b.get("quad")]
    blocks = [(box(q), BLOCK) for q in d.get("dontcare", []) if isinstance(q, dict) and "x1" in q]
    yield PART1 / "img" / json_path.relative_to(PART1 / "json").with_suffix(".jpg"), lines, [], blocks


def surroundings(page, box, vertical, interpolation):
    """The line with half a line height around it (0.6 at the ends), turned and scaled like the training images."""
    x, y, w, h = box
    size = w if vertical else h
    px, py = (0.5, 0.6) if vertical else (0.6, 0.5)
    x0, x1, y0, y1 = (int(round(v)) for v in (x - px * size, x + w + px * size, y - py * size, y + h + py * size))
    if x0 < 0 or y0 < 0 or x1 > page.shape[1] or y1 > page.shape[0]:
        return None
    crop = np.ascontiguousarray(np.rot90(page[y0:y1, x0:x1]) if vertical else page[y0:y1, x0:x1])
    s = HEIGHT / size
    return cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))),
                      interpolation=interpolation)


def find_kinds(side, dark, region):
    """What lies in one strip: kind -> (distance from the line, thickness)."""
    n = dark.shape[1] if side in "SE" else dark.shape[0]
    free = dark & (region == FREE)
    out = {}

    def distance(index):
        return int(min((n - 1 - i) if side in "ST" else i for i in index))

    share = free.mean(0 if side in "SE" else 1)
    full = np.flatnonzero(share >= 0.6)
    if side in "SE" and full.size:
        groups = np.split(full, np.flatnonzero(np.diff(full) > 1) + 1)
        nearest = min(groups, key=distance)
        thick = int((share[max(0, nearest[0] - 2):nearest[-1] + 3] >= 0.4).sum())
        out["rule"] = (distance(nearest), thick)
    if side in "TB":
        if full.size:
            out["side_rule"] = (distance(full), 1)
        for code, kind, least in ((LINE, "neighbour", 12), (PUNCTUATION, "punctuation", 4), (RUBY, "ruby", 8)):
            mask = dark & (region == code)
            if mask.sum() >= least:
                out[kind] = (distance(np.flatnonzero(mask.any(1))), 1)
    if not full.size:
        _, _, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=8)
        x, y, w, h, area = stats[1:].T
        if ((area >= 2) & (area <= 40) & (x > 0) & (y > 0) & (x + w < free.shape[1]) & (y + h < free.shape[0])).any():
            out["speck"] = (0, 1)
    return out


def nearest_dark(pixels, side, paper, ink):
    profile = (pixels < paper - 0.4 * (paper - ink)).any(0 if side in "SE" else 1)
    index = np.flatnonzero(profile)
    if not index.size:
        return len(profile)
    return int(len(profile) - 1 - index[-1] if side in "ST" else index[0])


def strips_of_page(img_path, lines, marks, blocks, limit):
    grey = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        return []
    region = np.zeros(grey.shape, np.uint8)
    for boxes, code in ((blocks, None), (lines, LINE), ([(m, None) for m in marks], PUNCTUATION)):
        for (x, y, w, h), own in boxes:
            region[max(0, y):y + h, max(0, x):x + w] = own if code is None else code
    if limit and len(lines) > limit:
        lines = random.Random(img_path.stem).sample(lines, limit)
    out = []
    for box, vertical in lines:
        x, y, w, h = box
        size, length = (w, h) if vertical else (h, w)
        if size < 14 or length < 2.5 * size or length * HEIGHT / size > MAX_TRAIN_WIDTH:
            continue
        own = region.copy()
        own[max(0, y):y + h, max(0, x):x + w] = SELF
        g = surroundings(grey, box, vertical, cv2.INTER_AREA)
        if g is None:
            continue
        o = surroundings(own, box, vertical, cv2.INTER_NEAREST)
        r0, r1 = HEIGHT // 2, HEIGHT // 2 + HEIGHT
        c0 = round(0.6 * HEIGHT)
        c1 = c0 + round(length * HEIGHT / size)
        if r1 > g.shape[0] or c1 > g.shape[1]:
            continue
        free = o == FREE
        paper = float(np.median(g[free] if free.sum() > 200 else g))
        ink = float(np.percentile(g[r0:r1, c0:c1], 3))
        if paper - ink < 40:
            continue
        for side, cut in (("S", np.s_[r0:r1, max(0, c0 - DEPTH):c0]), ("E", np.s_[r0:r1, c1:c1 + DEPTH]),
                          ("T", np.s_[max(0, r0 - DEPTH):r0, c0:c1]), ("B", np.s_[r1:r1 + DEPTH, c0:c1])):
            if min(g[cut].shape) < 4:
                continue
            near = nearest_dark(g[cut], side, paper, ink)
            kinds = find_kinds(side, g[cut] < paper - 0.4 * (paper - ink), o[cut])
            if "speck" in kinds:
                kinds["speck"] = (near, 1)
            kinds = {k: v for k, v in kinds.items() if v[0] <= MAX_DIST}
            if kinds:
                out.append(Strip(g[cut].copy(), side, vertical, paper, ink, near, kinds))
    return out


def cut_strips(job):
    part, path = job
    pages = read_part2(path) if part == 2 else read_part1(path)
    return [s for page in pages for s in strips_of_page(*page, limit=0 if part == 2 else LINES_PER_PAGE)]


def page_files():
    out = [(2, p) for p in sorted(PART2.glob("*/*/xml/*.xml")) if p.parent.parent.name not in test_books()]
    out += [(1, p) for p in sorted(PART1.glob("json/*/*.json"))
            if p.stem.split("_")[0] not in test_books() and not is_val_page(p.stem)]
    return out


# ---- attaching strips to a line ------------------------------------------------------------------------------------


def measure(img):
    """Paper and ink color of a line and the box of its text, or None if it is not dark text on light paper."""
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    flat, g = img.reshape(-1, 3).astype(np.float32), grey.reshape(-1)
    light, dark = g >= np.percentile(g, 50), g <= np.percentile(g, 3)
    paper, ink = float(np.median(g[light])), float(g[dark].mean())
    if paper - ink < 40 or paper < 110:
        return None
    mask = grey < paper - 0.35 * (paper - ink)
    cols, rows = np.flatnonzero(mask.sum(0) >= 2), np.flatnonzero(mask.sum(1) >= 2)
    if not cols.size or not rows.size:
        return None
    return {"paper": np.median(flat[light], 0), "ink": flat[dark].mean(0), "noise": float(g[light].std()),
            "box": (int(cols[0]), int(cols[-1]), int(rows[0]), int(rows[-1]))}


def recolor(grey, paper, ink, look, rng, opacity=1.0):
    """Draw a grey strip in the paper and ink colors of the line."""
    t = np.clip((paper - grey.astype(np.float32)) / max(1.0, paper - ink), 0.0, 1.15) * opacity
    out = look["paper"] + t[..., None] * (look["ink"] - look["paper"])
    if look["noise"] > 0.5:
        out = out + rng.normal(0, look["noise"], grey.shape)[..., None] * (1 - np.clip(t, 0, 1))[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def attach(img, strip, kind, look, box, rng):
    """Put the strip on the free paper at the edge if there is room, else make the image larger."""
    dist, thick = strip.kinds[kind]
    opacity = float(rng.uniform(0.7, 1.0))
    h, w = img.shape[:2]
    first = strip.side in "ST"
    if strip.side in "SE":
        k = min(strip.pixels.shape[1], dist + thick + int(rng.integers(0, 4)))
        piece = strip.pixels[:, -k:] if first else strip.pixels[:, :k]
        piece = recolor(piece, strip.paper, strip.ink, look, rng, opacity)
        if h != HEIGHT:
            piece = cv2.resize(piece, (k, h), interpolation=cv2.INTER_AREA)
        margin, axis = (box[0] if first else w - 1 - box[1]), 1
    else:
        k = min(strip.pixels.shape[0], dist + int(rng.integers(1, 4)))
        band = strip.pixels[-k:] if first else strip.pixels[:k]
        n = band.shape[1]
        full = np.full((k, w), strip.paper, np.float32)
        if n >= w:
            o = int(rng.integers(0, n - w + 1))
            full[:] = band[:, o:o + w]
        else:
            o = int(rng.integers(0, w - n + 1))
            full[:, o:o + n] = band
        piece = recolor(full, strip.paper, strip.ink, look, rng, opacity)
        margin, axis = (box[2] if first else h - 1 - box[3]), 0
    if margin >= k + GAP:
        out = img.copy()
        where = slice(0, k) if first else slice(-k, None)
        where = (slice(None), where) if axis == 1 else (where, slice(None))
        out[where] = np.minimum(out[where], piece)
        return out
    need = max(0, GAP - margin - strip.near)
    blank = recolor(np.full((h, need) if axis == 1 else (need, w), 255.0, np.float32), 255.0, 0.0, look, rng)
    return np.concatenate([piece, blank, img] if first else [img, blank, piece], axis)


def add_strips(img, strips, rng):
    """`strips` is a list of (strip, kind), one per side. Returns the new image or None."""
    look = measure(img)
    if look is None:
        return None
    x0, x1, y0, y1 = look["box"]
    out = img
    for strip, kind in sorted(strips, key=lambda s: s[0].side not in "TB"):  # bands first: they change the height
        h, w = out.shape[:2]
        out = attach(out, strip, kind, look, (x0, x1, y0, y1), rng)
        if strip.side == "T":
            y0, y1 = y0 + out.shape[0] - h, y1 + out.shape[0] - h
        if strip.side == "S":
            x0, x1 = x0 + out.shape[1] - w, x1 + out.shape[1] - w
    if out.shape[0] != HEIGHT:
        out = cv2.resize(out, (max(1, round(out.shape[1] * HEIGHT / out.shape[0])), HEIGHT), interpolation=cv2.INTER_AREA)
    return out


# ---- the list --------------------------------------------------------------------------------------------------------


class Builder:
    def __init__(self, strips):
        self.rnd = random.Random(SEED)
        self.rng = np.random.default_rng(SEED)
        self.strips = {}
        for s in strips:
            for kind in s.kinds:
                self.strips.setdefault((s.vertical, s.side, kind), []).append(s)
        self.rows = []

    def strip(self, vertical, side, kinds):
        for _ in range(12):
            kind = self.rnd.choices(*kinds)[0]
            options = self.strips.get((vertical, side, kind))
            if options:
                return self.rnd.choice(options), kind
        return None

    def choose(self, group, vertical, busy=""):
        r, rule = self.rnd, (["rule"], [1])
        if group == "rule":
            out = [self.strip(vertical, s, rule) for s in r.choices(["S", "E", "SE"], [0.45, 0.35, 0.20])[0]]
            if r.random() < 0.2:
                out.append(self.strip(vertical, r.choice("TB"), BAND_KINDS))
        elif group == "band":
            out = [self.strip(vertical, s, BAND_KINDS) for s in r.choices(["T", "B", "TB"], [0.4, 0.4, 0.2])[0]]
        elif group == "speck":
            out = [self.strip(vertical, r.choice("SETB"), (["speck"], [1]))]
        else:
            side = r.choice([s for s in "SETB" if s != busy])
            out = [self.strip(vertical, side, rule if side in "SE" else BAND_KINDS)]
        return None if None in out else out

    def add(self, group, label, img, vertical, busy=""):
        for _ in range(4):
            strips = self.choose(group, vertical, busy)
            if strips is None:
                continue
            out = add_strips(img, strips, self.rng)
            if out is None:
                return False
            if out.shape[1] <= MAX_TRAIN_WIDTH:
                path = OUT / group / f"{len(self.rows):05d}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
                self.rows.append((str(path), label, out.shape[1]))
                return True
        return False


def is_vertical(path):
    """True or False from the folder name; None for sources where the direction is not reliable."""
    parts = Path(path).parts
    if "icdar_mlt" in parts or "ndl_oneline" in parts:
        return None
    return "vertical" in parts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count()))
    ap.add_argument("--scale", type=float, default=1.0, help="share of the lines and of the pages, for a quick test")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    pages = page_files()
    random.Random(SEED).shuffle(pages)
    pages = pages[:max(1, round(len(pages) * min(1, a.scale * 3)))]
    with Pool(a.workers) as pool:
        strips = [s for part in pool.imap(cut_strips, pages, chunksize=4) for s in part]
    print(f"strips: {len(strips):,} from {len(pages):,} files")
    shutil.rmtree(OUT, ignore_errors=True)

    b = Builder(strips)
    names = ("real_short", "real_long", "book_flat", "book_background", "rare_kanji", "kanji_drill", "punctuation_drill")
    lines = [(p, t, w, v) for n in names for p, t, w in read_list(n) if (v := is_vertical(p)) is not None]
    b.rnd.shuffle(lines)

    # Lines whose own first or last character sits at the edge
    goal, done = round(KEEP * a.scale), 0
    for path, label, width, vertical in lines:
        if done == goal:
            break
        if label[0] not in EDGE_CHARS and label[-1] not in EDGE_CHARS:
            continue
        img = cv2.imread(path)
        look = measure(img)
        at_start = label[0] in EDGE_CHARS
        if look is None or (look["box"][0] if at_start else img.shape[1] - 1 - look["box"][1]) > 6:
            continue
        if done % 2 == 0:
            b.rows.append((path, label, width))
            done += 1
        else:
            done += b.add("keep", label, img, vertical, busy="S" if at_start else "E")

    b.rnd.shuffle(lines)
    queue = iter(lines)
    for group, n in (("rule", RULES), ("band", BANDS), ("speck", SPECKS)):
        done = 0
        while done < round(n * a.scale):
            path, label, _, vertical = next(queue)
            if vertical == (b.rnd.random() < 0.85):  # 85% vertical lines
                done += b.add(group, label, cv2.imread(path), vertical)
    write_list("edge", b.rows)
    wanted = sum(round(n * a.scale) for n in (KEEP, RULES, BANDS, SPECKS))
    if len(b.rows) < wanted:
        print(f"  {wanted - len(b.rows):,} of {wanted:,} edge lines couldn't be made", file=sys.stderr)


if __name__ == "__main__":
    main()
