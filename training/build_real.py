"""Cut the real text lines out of the page scans and write the real training and validation lists.

    python training/build_real.py [--workers 12] [--dry-run]

Lists written to data/lists/:
  real_short, real_long          training
  val_real_short, val_real_long  validation (pages kept out of training)

Rules:
  - A page belongs to validation or training as a whole, by a hash of its name.
  - Every line from the 380 test books (assets/test_books.txt) is left out.
  - ICDAR crops that are pixel-identical to an ICDAR test crop are left out.
  - NDL lines marked as written right to left are left out.
  - Lines with a character outside the dictionary, or marked unreadable (〓), are left out.
Vertical lines are stored turned 90 degrees counter-clockwise, so every image is a horizontal strip.
"""

import argparse
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from common import (
    DATA,
    HEIGHT,
    MAX_TRAIN_WIDTH,
    RAW,
    bucket,
    dictionary,
    is_val_page,
    nfkc,
    normalize_label,
    test_books,
    write_list,
)

PART1 = RAW / "ndl_pdm1" / "tosho_all_linejson"
PART2 = RAW / "ndl_ndlocr"
ONELINE = RAW / "ndl_oneline"
MLT19, MLT17 = RAW / "icdar2019_mlt", RAW / "icdar2017_mlt"
OUT = DATA / "real"
SHORT_MAX = 480  # px; "short" lines are at most this wide at height 48, "long" lines are wider
LONG_MAX = 2400

# The photo shows …, the annotation has full stops.
LABEL_FIXES = {
    ("mlt19_real_tr_img_06827", 14): "1.駐車の際には…",
    ("mlt17_train_gt_img_4829", 14): "1.駐車の際には…",
}


# ---- cutting -------------------------------------------------------------------------------------------------------


def cut_box(page, x, y, w, h):
    ph, pw = page.shape[:2]
    x1, y1, x2, y2 = max(0, x), max(0, y), min(pw, x + w), min(ph, y + h)
    return page[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None


def cut_quad(page, points):
    """Straighten a four-point box."""
    p = np.array(points, np.float32)
    s, d = p.sum(1), p[:, 1] - p[:, 0]
    src = np.array([p[s.argmin()], p[d.argmin()], p[s.argmax()], p[d.argmax()]], np.float32)
    w = int(max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3])))
    h = int(max(np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1])))
    if w < 2 or h < 2:
        return None
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    return cv2.warpPerspective(page, cv2.getPerspectiveTransform(src, dst), (w, h), flags=cv2.INTER_LINEAR)


def usable(raw_text):
    """The label, or None. Lengths are counted after plain NFKC, where … is three characters."""
    text = raw_text.strip()
    plain = nfkc(text)
    if not text or not plain or any(c not in dictionary() for c in plain):
        return None
    return normalize_label(text)


def strips(crop, raw_text, vertical, want_long):
    """Yield ("short" | "long", image) for one line at height 48."""
    if vertical:
        crop = np.rot90(crop)
    h, w = crop.shape[:2]
    length = len(nfkc(raw_text.strip()))
    short_w = int(w * (HEIGHT / h))
    if 10 <= short_w <= SHORT_MAX and length <= (22 if vertical else 40):
        yield "short", cv2.resize(crop, (short_w, HEIGHT), interpolation=cv2.INTER_LINEAR)
    long_w = round(w * HEIGHT / h)
    # The model reads one step per 8 px, so a long line also needs enough steps for its text.
    if want_long and SHORT_MAX < long_w <= LONG_MAX and min(long_w, MAX_TRAIN_WIDTH) // 8 >= length + 15:
        yield "long", cv2.resize(crop, (long_w, HEIGHT), interpolation=cv2.INTER_LINEAR)


def role(source, page, group, has_short):
    """train, val or test. Half of the held-out pages were set aside for testing; those with long lines only stayed in
    validation. The one-line images were divided image by image."""
    if not is_val_page(page):
        return "train"
    return "test" if has_short and bucket(f"{source}_val/{group}") < 500 else "val"


def save(source, split, kind, vertical, name, img, dry_run):
    path = OUT / source / f"{split}_{kind}" / ("vertical" if vertical else "horizontal") / f"{name}.jpg"
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return str(path)


# ---- the sources ---------------------------------------------------------------------------------------------------


def lines_part1(json_path):
    page = json_path.stem
    if page.split("_")[0] in test_books():
        return
    img = cv2.imread(str(PART1 / "img" / json_path.relative_to(PART1 / "json").with_suffix(".jpg")))
    if img is None:
        return
    for box in json.loads(json_path.read_text(encoding="utf-8")).get("boxes", []):
        if box.get("quad"):
            q = box["quad"]
            crop = cut_quad(img, [[q[f"x{i}"], q[f"y{i}"]] for i in range(1, 5)])
            yield page, box.get("box_id", 0), box.get("text", ""), crop, box.get("orientation") == "vertical"


def lines_part2(xml_path):
    book = xml_path.parent.parent.name
    if book in test_books():
        return
    root = ET.parse(xml_path).getroot()
    ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
    for page_el in root.iter(f"{ns}PAGE"):
        name = page_el.get("IMAGENAME", "")
        img = cv2.imread(str(xml_path.parent.parent / "img" / name)) if name else None
        if img is None:
            continue
        for i, line in enumerate(page_el.iter(f"{ns}LINE")):
            text = line.get("STRING", "")
            if "〓" in text or line.get("DIRECTION") == "右から左":
                continue
            x, y, w, h = (int(line.get(k, 0)) for k in ("X", "Y", "WIDTH", "HEIGHT"))
            if w > 0 and h > 0:
                yield f"{book}_{Path(name).stem}", i, text, cut_box(img, x, y, w, h), h > w


def lines_oneline(row):
    name, text, direction = row
    page = "_".join(name.split("_")[:2])
    if page.split("_")[0] in test_books():
        return
    vertical = direction == "tate"
    sub = "oneline_tate" if vertical else "oneline_yoko"
    yield page, Path(name).stem, text, cv2.imread(str(ONELINE / "ocronelinepdmdataset" / sub / name)), vertical


def lines_icdar(job):
    tag, gt_path, image_dirs = job
    words = []
    for line in gt_path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.strip().split(",", 9)
        if len(parts) == 10 and parts[8].strip() == "Japanese" and parts[9].strip() not in ("", "###"):
            words.append(([float(v) for v in parts[:8]], parts[9].strip()))
    if not words:
        return
    stem = gt_path.stem.removeprefix("gt_")
    files = [d / (stem + ext) for d in image_dirs for ext in (".jpg", ".jpeg", ".png")]
    path = next((f for f in files if f.exists()), None)
    img = cv2.imread(str(path)) if path else None
    if img is None:
        return
    page = f"{tag}_{gt_path.stem}"
    for i, (c, text) in enumerate(words):
        crop = cut_quad(img, [c[j:j + 2] for j in range(0, 8, 2)])
        vertical = crop is not None and crop.shape[0] > crop.shape[1] * 1.5
        yield page, i, LABEL_FIXES.get((page, i), text), crop, vertical


READERS = {"ndl_pdm1": lines_part1, "ndl_ndlocr": lines_part2, "ndl_oneline": lines_oneline, "icdar_mlt": lines_icdar}


def jobs():
    out = [("ndl_pdm1", p) for p in sorted(PART1.glob("json/*/*.json"))]
    out += [("ndl_ndlocr", p) for p in sorted(PART2.glob("*/*/xml/*.xml"))]
    tsv = ONELINE / "labeldata_pdm.tsv"
    if tsv.exists():
        rows = [r.split("\t") for r in tsv.read_text(encoding="utf-8").splitlines()]
        out += [("ndl_oneline", tuple(r[:3])) for r in rows if len(r) >= 3]
    for tag, gt_dir, image_dirs in (
        ("mlt19_real", MLT19 / "train", [MLT19 / "train" / "ImagesPart1", MLT19 / "train" / "ImagesPart2"]),
        ("mlt19_synth", MLT19 / "synth_japanese" / "Japanese", [MLT19 / "synth_japanese" / "Japanese"]),
        ("mlt17_train", MLT17 / "train", [MLT17 / "train"]),
        ("mlt17_val", MLT17 / "val", [MLT17 / "val"]),
    ):
        labels = sorted(gt_dir.glob("*.txt"))
        if not labels:
            print(f"No label files in {gt_dir}: these lines will be missing", file=sys.stderr)
        out += [("icdar_mlt", (tag, gt, image_dirs)) for gt in labels]
    return out


def work(args):
    (source, item), dry_run = args
    lines = []
    for page, idx, raw, crop, vertical in READERS[source](item):
        label = usable(raw)
        if label is not None and crop is not None and crop.size:
            images = list(strips(crop, raw, vertical, want_long=source in ("ndl_pdm1", "ndl_ndlocr")))
            lines += [(page, idx, label, vertical, kind, img) for kind, img in images]
    with_short = {page for page, *_, kind, _ in lines if kind == "short"}
    rows = []
    for page, idx, label, vertical, kind, img in lines:
        name = f"{idx}" if source == "ndl_oneline" else f"{page}_{idx:04d}"
        split = role(source, page, name if source == "ndl_oneline" else page, page in with_short)
        if split == "test" and source != "icdar_mlt":
            continue
        pixels = hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest() if source == "icdar_mlt" else None
        path = None if split == "test" else save(source, split, kind, vertical, name, img, dry_run)
        rows.append((split, kind, path, label, img.shape[1], pixels))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count()))
    ap.add_argument("--dry-run", action="store_true", help="write the lists but not the images")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    with Pool(a.workers) as pool:
        rows = [r for part in pool.imap(work, ((j, a.dry_run) for j in jobs()), chunksize=8) for r in part]
    icdar_test = {r[5] for r in rows if r[0] == "test"}
    print(f"ICDAR test crops: {sum(r[0] == 'test' for r in rows):,}")
    for split, prefix in (("train", ""), ("val", "val_")):
        for kind in ("short", "long"):
            write_list(f"{prefix}real_{kind}", [
                (path, label, width) for s, k, path, label, width, pixels in rows
                if s == split and k == kind and (pixels is None or pixels not in icdar_test)])


if __name__ == "__main__":
    main()
