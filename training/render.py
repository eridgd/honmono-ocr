"""Draw one line of Japanese text with Pillow.

Vertical text is drawn top to bottom with the font's vertical glyphs, then turned 90 degrees counter-clockwise, so
the result is always a horizontal strip. Pillow must have Raqm support (its Linux and macOS wheels do).
"""

import io
import logging
import re
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables import otTables
from PIL import Image, ImageDraw, ImageFont
from style import rgb

logging.getLogger("fontTools").setLevel(logging.ERROR)  # old fonts give many harmless warnings

MARGIN = 4
OUTLINE_GREY = 128
RUBY = re.compile(r"<ruby>(.*?)<rt>(.*?)</rt></ruby>")
SMALL = re.compile(r"<small>(.*?)</small>")

# These fonts draw 「」 in vertical text as hollow double brackets.
BROKEN_VERTICAL = {"mikachan.ttf": "「」", "mikachan-P.ttf": "「」"}
SMALL_KANA = frozenset("ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶㇰㇱㇲㇳㇴㇵㇶㇷㇸㇹㇺㇻㇼㇽㇾㇿ")


# ---- fonts ---------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=256)
def load_font(path, size):
    return ImageFont.truetype(path, size, index=0, layout_engine=ImageFont.Layout.RAQM)


@lru_cache(maxsize=256)
def _vertical_info(path):
    """(patched font bytes or None, has vertical glyphs).

    Characters are drawn one at a time. Punctuation then has no script of its own, and some fonts list their vertical
    glyphs only under the kana script, so 、。「」ー would come out in their horizontal form. For those fonts a copy in
    memory lists the feature under every script.
    """
    font = TTFont(path, fontNumber=0)
    if "GSUB" not in font or font["GSUB"].table.FeatureList is None:
        return None, False
    gsub = font["GSUB"].table
    features = gsub.FeatureList.FeatureRecord
    scripts = gsub.ScriptList.ScriptRecord
    languages = []
    for s in scripts:
        languages.append((s.ScriptTag, "dflt", s.Script.DefaultLangSys))
        languages += [(s.ScriptTag, r.LangSysTag.strip(), r.LangSys) for r in s.Script.LangSysRecord]

    def vert(lang):
        return [i for i in lang.FeatureIndex if features[i].FeatureTag == "vert"] if lang is not None else []

    order = sorted(languages, key=lambda r: (r[0] != "DFLT", r[0] != "kana", r[1] != "dflt"))
    donor = next((vert(lang) for _, _, lang in order if vert(lang)), None)
    if donor is None:
        return None, False
    defaults = {s.ScriptTag: s.Script.DefaultLangSys for s in scripts}
    if vert(defaults.get("DFLT", defaults.get("latn"))) and not any(k in font for k in ("mort", "morx")):
        return None, True  # works as it is

    def new_language():
        lang = otTables.LangSys()
        lang.LookupOrder, lang.ReqFeatureIndex = None, 0xFFFF
        lang.FeatureIndex, lang.FeatureCount = list(donor), len(donor)
        return lang

    for _, _, lang in languages:
        if lang is not None and not vert(lang):
            lang.FeatureIndex = sorted(set(lang.FeatureIndex) | set(donor))
            lang.FeatureCount = len(lang.FeatureIndex)
    for s in scripts:
        if s.Script.DefaultLangSys is None:
            s.Script.DefaultLangSys = new_language()
    if "DFLT" not in defaults and "latn" not in defaults:
        record = otTables.ScriptRecord()
        record.ScriptTag, record.Script = "DFLT", otTables.Script()
        record.Script.DefaultLangSys = new_language()
        record.Script.LangSysRecord, record.Script.LangSysCount = [], 0
        scripts.insert(0, record)
        gsub.ScriptList.ScriptCount = len(scripts)
    for k in ("mort", "morx"):
        if k in font:
            del font[k]
    out = io.BytesIO()
    font.save(out)
    return out.getvalue(), True


def can_draw_vertically(path, text):
    bad = BROKEN_VERTICAL.get(Path(path).name, "")
    return _vertical_info(path)[1] and not any(c in bad for c in text)


@lru_cache(maxsize=256)
def _load_vertical(path, size):
    data = _vertical_info(path)[0]
    if data is None:
        return load_font(path, size)
    return ImageFont.truetype(io.BytesIO(data), size, index=0, layout_engine=ImageFont.Layout.RAQM)


def _is_full_size(ch):
    """Kanji and full-size kana have no vertical form."""
    o = ord(ch)
    return ch not in SMALL_KANA and (
        0x3041 <= o <= 0x3096 or 0x309D <= o <= 0x309E or 0x30A1 <= o <= 0x30FA or 0x30FD <= o <= 0x30FE
        or 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x3FFFF)


@lru_cache(maxsize=256)
def _must_turn_dash(path):
    """True if the font has no vertical ー, so that it has to be turned by hand."""
    f = _load_vertical(path, 64)

    def glyph(features):
        mask, offset = f.getmask2("ー", mode="L", features=features)
        return mask.size, offset, bytes(mask)

    return can_draw_vertically(path, "") and glyph(["vert"]) == glyph(None)


@lru_cache(maxsize=None)
def ellipsis_on_baseline(path):
    """True if the font draws … like three full stops, so that the two cannot be told apart in an image."""
    font = load_font(path, 48)

    def height(text):
        img = Image.new("L", (240, 144), 255)
        ImageDraw.Draw(img).text((24, 24), text, fill=0, font=font)
        rows = (np.array(img) < 128).sum(1)
        return float(np.average(np.arange(144), weights=rows)) if rows.any() else None

    stops = height("...")
    if stops is None:
        return False
    return any(y is None or abs(y - stops) < 0.12 * 48 for y in (height("…"), height("‥")))


# ---- drawing in grey: 0 text, 128 outline, 255 background --------------------------------------------------------


def _parts(markup):
    """Split a line into (kind, text, reading). Kinds: plain (one character), ruby, small."""
    out, pos = [], 0
    while pos < len(markup):
        if m := RUBY.match(markup, pos):
            out.append(("ruby", m.group(1), m.group(2)))
        elif m := SMALL.match(markup, pos):
            out.append(("small", m.group(1), None))
        else:
            out.append(("plain", markup[pos], None))
        pos = m.end() if m else pos + 1
    return out


def _stroke(width):
    return {"stroke_width": width, "stroke_fill": OUTLINE_GREY} if width else {}


def _horizontal(markup, path, size, spacing, stroke):
    font, small = load_font(path, size), load_font(path, max(8, int(size * 0.6)))
    parts, kw, gap = _parts(markup), _stroke(stroke), size * spacing
    ruby_size = max(8, size // 2)
    ruby_font = load_font(path, ruby_size)
    above = ruby_size + 2 if any(k == "ruby" for k, _, _ in parts) else 0
    width = 0
    for kind, text, reading in parts:
        if kind == "ruby":
            width += max(sum(font.getlength(c) for c in text), ruby_font.getlength(reading))
            width += gap * (len(text) - 1)
        elif kind == "small":
            width += small.getlength(text)
        else:
            width += font.getlength(text) + gap
    img = Image.new("L", (int(width) + 2 * MARGIN + size + 2 * stroke, above + 2 * size + 2 * MARGIN + 2 * stroke), 255)
    draw = ImageDraw.Draw(img)
    x, y = float(MARGIN + stroke), MARGIN + above + stroke
    for kind, text, reading in parts:
        if kind == "ruby":
            w = 0.0
            for c in text:
                draw.text((x + w, y), c, fill=0, font=font, **kw)
                w += font.getlength(c) + gap
            w -= gap
            draw.text((x + (w - ruby_font.getlength(reading)) / 2, y - ruby_size - 2), reading, fill=0, font=ruby_font)
            x += w + gap
        else:
            f = small if kind == "small" else font
            draw.text((x, y), text, fill=0, font=f, **kw)
            x += f.getlength(text) + gap
    return np.array(img)


def _block(lines, path, size, spacing, line_height, indent, stroke):
    """Several horizontal lines in one image."""
    font, kw, gap = load_font(path, size), _stroke(stroke), size * spacing
    step, first = int(size * line_height), size if indent else 0
    width = max(sum(font.getlength(c) + gap for c in line) for line in lines)
    img = Image.new("L", (int(width) + first + 2 * MARGIN + size + 2 * stroke,
                          step * len(lines) + 2 * MARGIN + size + 2 * stroke), 255)
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        x = float(MARGIN + stroke + (first if i == 0 else 0))
        for c in line:
            draw.text((x, MARGIN + stroke + i * step), c, fill=0, font=font, **kw)
            x += font.getlength(c) + gap
    return np.array(img)


def _draw_turned(img, ch, font, cx, cy, kw):
    """Draw a character turned 90 degrees clockwise around (cx, cy)."""
    s = 3 * font.size
    tile = Image.new("L", (s, s), 255)
    box = font.getbbox("国")
    ImageDraw.Draw(tile).text((s / 2 - font.getlength(ch) / 2, s / 2 - (box[1] + box[3]) / 2), ch, fill=0, font=font,
                              **kw)
    tile = np.rot90(np.array(tile), k=-1)
    x, y = int(round(cx - s / 2)), int(round(cy - s / 2))
    page = np.array(img)
    y1, y2, x1, x2 = max(0, y), min(page.shape[0], y + s), max(0, x), min(page.shape[1], x + s)
    if y2 > y1 and x2 > x1:
        page[y1:y2, x1:x2] = np.minimum(page[y1:y2, x1:x2], tile[y1 - y:y2 - y, x1 - x:x2 - x])
        img.paste(Image.fromarray(page))


def _vertical(text, path, size, spacing, stroke):
    kw, step = _stroke(stroke), size + int(size * spacing)
    width = int(size * 1.8) + 2 * stroke
    img = Image.new("L", (width, step * len(text) + 2 * MARGIN + 2 * stroke), 255)
    broken = BROKEN_VERTICAL.get(Path(path).name, "")
    y = MARGIN + stroke
    for ch in text:
        if ch == "ー" and _must_turn_dash(path):
            font = _load_vertical(path, size)
            box = font.getbbox("国")
            _draw_turned(img, ch, font, width / 2, y + (box[1] + box[3]) / 2, kw)
        else:
            font = (load_font if _is_full_size(ch) or ch in broken else _load_vertical)(path, size)
            box = font.getbbox(ch, features=["vert"])
            x = (width - (box[2] - box[0])) / 2 - box[0]
            ImageDraw.Draw(img).text((x, y), ch, fill=0, font=font, features=["vert"], **kw)
        y += step
    grey = _trim(np.array(img), 2)
    return None if grey is None else cv2.rotate(grey, cv2.ROTATE_90_COUNTERCLOCKWISE)


def _trim(grey, margin):
    ink = grey < 250
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    if not len(rows):
        return None
    out = grey[max(0, rows[0] - margin):rows[-1] + margin + 1, max(0, cols[0] - margin):cols[-1] + margin + 1]
    return out if min(out.shape) >= 5 else None


# ---- effects and color --------------------------------------------------------------------------------------------


def _shadow(grey, offset, blur):
    h, w = grey.shape
    move = np.float32([[1, 0, offset], [0, 1, offset]])
    shade = cv2.warpAffine((grey < 200).astype(np.float32), move, (w, h))
    shade = 255.0 - cv2.GaussianBlur(shade, (2 * blur + 1, 2 * blur + 1), 0) * 60.0
    out = grey.astype(np.float32)
    return np.clip(np.where(grey >= 200, np.minimum(out, shade), out), 0, 255).astype(np.uint8)


def _gradient(grey, direction):
    """Let the text fade from black to dark grey across the line."""
    mask = grey < OUTLINE_GREY
    if not mask.any():
        return grey
    ramps = []
    for axis, n in ((0, grey.shape[1]), (1, grey.shape[0])):
        at = np.flatnonzero(mask.any(axis))
        ramps.append(np.clip((np.arange(n, dtype=np.float32) - at[0]) / max(at[-1] - at[0], 1), 0, 1))
    across, down = np.broadcast_to(ramps[0][None, :], grey.shape), np.broadcast_to(ramps[1][:, None], grey.shape)
    ramp = {"horizontal": across, "vertical": down, "diagonal": (across + down) / 2}[direction]
    out = grey.astype(np.float32)
    out[mask] = ramp[mask] * 80.0
    return out.astype(np.uint8)


def _color(grey, bg, text, outline):
    """Map grey to color. `bg` is a color or a BGR image of the same size."""
    fg = np.array(rgb(text), np.float32)
    back = bg[:, :, ::-1].astype(np.float32) if isinstance(bg, np.ndarray) else np.float32(rgb(bg))
    back = np.broadcast_to(back, (*grey.shape, 3))
    g = grey.astype(np.float32)[:, :, None]
    if outline is None:
        t = g / 255.0
        out = t * back + (1.0 - t) * fg
    else:
        line = np.array(rgb(outline), np.float32)
        t_up, t_low = (g - OUTLINE_GREY) / (255.0 - OUTLINE_GREY), g / float(OUTLINE_GREY)
        out = np.where(g >= OUTLINE_GREY, t_up * back + (1.0 - t_up) * line, t_low * line + (1.0 - t_low) * fg)
    return out[:, :, ::-1].astype(np.uint8)


def draw_line(text, font_path, style, vertical=False, markup=None, lines=None, backgrounds=None):
    """Return a BGR image with a margin around the text, or None if nothing was drawn.

    markup  the text with <ruby>…<rt>…</rt></ruby> and <small>…</small> (horizontal lines only)
    lines   the text split into several lines, drawn as a block
    """
    size, spacing, effect = style["size"], style["spacing"], style.get("effect")
    stroke = style.get("stroke", 0)
    if not text.strip():
        return None
    if vertical:
        grey = _vertical(text, font_path, size, spacing, stroke)
    elif lines:
        grey = _block(lines, font_path, size, spacing, style["line_height"], style["indent"], stroke)
    else:
        grey = _horizontal(markup or text, font_path, size, spacing, stroke)
    grey = None if grey is None else _trim(grey, MARGIN)
    if grey is None:
        return None
    if effect in ("shadow", "outline_shadow"):
        grey = _shadow(grey, style["shadow_offset"], style["shadow_blur"])
    if effect == "gradient":
        grey = _gradient(grey, style["gradient"])

    pad_h, pad_w = max(3, int(grey.shape[0] * 0.05)), max(5, int(grey.shape[1] * 0.05))
    grey = cv2.copyMakeBorder(grey, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=255)
    bg = backgrounds.sample(*grey.shape, style["text"]) if style["photo"] else style["bg"]
    return _color(grey, bg, style["text"], style.get("outline_color") if stroke else None)
