"""Random looks for a computer-rendered line: colors, size, spacing and text effects.

All draws use numpy's global generator, so a seed fixes the result.
"""

import numpy as np

PAPER = ["#ffffff", "#fefefe", "#fdfcf8", "#f8f5ec", "#f5f0e0", "#f0ebe0", "#e8e4d8", "#faf8f0", "#f2f0ea", "#eae6dc",
         "#f5f0d0", "#ede8d0", "#e5dfc8", "#f8f2e0", "#fffef5"]
INK = ["#000000", "#1a1a1a", "#2c2c2c", "#333333", "#0a0a0a", "#1c1810", "#2a2520", "#302820"]

# (background, text) pairs
TINTED = [("#E8F0FE", "#1A1A2E"), ("#FFF0F0", "#2D1F1F"), ("#F0F5E8", "#1A2E1A"), ("#FFF8E1", "#2E2A1A"),
          ("#F5E6F0", "#2E1A2A"), ("#E6F5F0", "#1A2E28"), ("#F0E8FF", "#1E1A2E"), ("#FFF5F0", "#2E1A10"),
          ("#E8FFF5", "#1A2E20"), ("#FFF0F8", "#2E1A22")]
INVERTED = [("#1A1A2E", "#E8E8F0"), ("#2D2D2D", "#F5F5F5"), ("#0A0A14", "#FFFFFF"), ("#1E1E1E", "#E0E0E0"),
            ("#14141E", "#D0D0E0"), ("#282828", "#F0F0F0"), ("#0F0F1A", "#E8E8FF"), ("#1A1414", "#FFE8E8")]
COLORED_TEXT = [("#FFFFFF", "#CC0000"), ("#FEFEFE", "#0000CC"), ("#FFFFFF", "#006600"), ("#FFFEF5", "#8B0000"),
                 ("#FDFCF8", "#003366"), ("#FFFFFF", "#4B0082")]
SIGN = [("#FFD700", "#000000"), ("#FF6B6B", "#FFFFFF"), ("#4CAF50", "#FFFFFF"), ("#2196F3", "#FFFFFF"),
        ("#FF9800", "#000000"), ("#9C27B0", "#FFFFFF")]
FAINT = [("#F5F0E0", "#A09080"), ("#E8E4D8", "#8A8070"), ("#FDFCF8", "#B0A8A0"), ("#F0EBE0", "#908070"),
         ("#FFFEF5", "#B8B0A0"), ("#F8F5EC", "#A8A090"), ("#FAF8F0", "#9A9080"), ("#F2F0EA", "#A0A098"),
         ("#EDE8D0", "#8E8870"), ("#E5DFC8", "#9A9480")]
POSTER = [("#000000", "#FFD700"), ("#000000", "#FF4444"), ("#000000", "#00FF88"), ("#1A1A2E", "#FF6EC7"),
          ("#0A0A14", "#00BFFF"), ("#FFFFFF", "#FF0066"), ("#FF0000", "#FFFFFF"), ("#0000AA", "#FFD700"),
          ("#2D0A3E", "#FF8C00"), ("#003300", "#00FF00"), ("#1A0A2E", "#E040FF"), ("#2E1A0A", "#FFB347"),
          ("#FFFFFF", "#0033CC"), ("#000000", "#FFFF00"), ("#800000", "#FFFFFF")]
# Text over a photographed background is always dark.
NEAR_BLACK = ["#000000", "#0A0A0A", "#101010", "#161616", "#1C1C1C", "#222222", "#1A1810", "#15110A", "#101820",
              "#0E1218"]
DARK_INK = ["#1A1A4A", "#1F1F5C", "#0D2B4A", "#1B2A4E", "#5C0A0A", "#4A0E0E", "#3D1A1A", "#5A1818", "#2A1810",
            "#3A2415", "#1F1810", "#0A2A1A", "#143B22"]


def rgb(hex_color):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def to_hex(color):
    return "#{:02X}{:02X}{:02X}".format(*color)


def hsl(h, s, light):
    """HSL to RGB, h in degrees."""
    c = (1 - abs(2 * light - 1)) * s
    x = c * (1 - abs((h / 60) % 2 - 1))
    sector = [(c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x)][min(5, int(h // 60))]
    m = light - c / 2
    return tuple(int((v + m) * 255) for v in sector)


def luminance(color):
    r, g, b = (v / 255 / 12.92 if v / 255 <= 0.04045 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    la, lb = luminance(a), luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def _pick(items):
    return items[np.random.randint(len(items))]


def _free_pair():
    """Any two colors with a contrast ratio of at least 4.5."""
    u = np.random.uniform
    for _ in range(50):
        bg_h, fg_h = u(0, 360), u(0, 360)
        if np.random.random() < 0.7:
            bg_s, bg_l, fg_s, fg_l = u(0, 0.3), u(0.7, 1.0), u(0.1, 0.8), u(0, 0.35)
        else:
            bg_s, bg_l, fg_s, fg_l = u(0.1, 0.8), u(0, 0.35), u(0, 0.3), u(0.7, 1.0)
        bg, fg = hsl(bg_h, bg_s, bg_l), hsl(fg_h, fg_s, fg_l)
        if contrast(bg, fg) >= 4.5:
            return to_hex(bg), to_hex(fg)
    return "#FFFFFF", "#000000"


def _color_pair():
    kinds = {"tinted": TINTED, "inverted": INVERTED, "text": COLORED_TEXT, "sign": SIGN, "faint": FAINT,
             "poster": POSTER, "free": None}
    kind = np.random.choice(list(kinds), p=[0.15, 0.15, 0.10, 0.10, 0.10, 0.15, 0.25])
    return _pick(kinds[kind]) if kinds[kind] else _free_pair()


def _outline_color(bg_hex, text_hex):
    """The candidate that stands out best from both the background and the text."""
    bg, fg = rgb(bg_hex), rgb(text_hex)
    sat, light = ((0.4, 0.9), (0.25, 0.45)) if luminance(bg) > 0.5 else ((0.3, 0.8), (0.55, 0.8))
    u = np.random.uniform
    options = [hsl(u(0, 360), u(*sat), u(*light)) for _ in range(20)]
    return to_hex(max(options, key=lambda c: min(contrast(c, bg), contrast(c, fg))))


def _effect(name, size, bg, text):
    p = {"effect": name}
    if name in ("outline", "outline_shadow"):
        p["stroke"] = max(1, int(size * np.random.uniform(0.04, 0.10)))
        p["outline_color"] = _outline_color(bg, text)
    if name in ("shadow", "outline_shadow"):
        p["shadow_offset"] = np.random.randint(1, 4)
        p["shadow_blur"] = np.random.randint(1, 4)
    if name == "gradient":
        p["gradient"] = np.random.choice(["horizontal", "vertical", "diagonal"])
    return p


def book_style(colored, backgrounds=False, block=False):
    """Look of one book line. With `backgrounds`, 85% of lines go on a photographed background."""
    size = int(np.random.uniform(16, 32))
    line_height = np.random.uniform(1.4, 2.0)
    spacing = np.random.uniform(0, 0.12)
    photo = bool(backgrounds and np.random.random() < 0.85)
    if photo:
        bg, text = "#FFFFFF", _pick(NEAR_BLACK if np.random.random() < 0.70 else DARK_INK)
    elif colored:
        bg, text = _color_pair()
    else:
        bg, text = str(np.random.choice(PAPER)), str(np.random.choice(INK))
    p = {"size": size, "line_height": line_height, "spacing": spacing, "bg": bg, "text": text, "photo": photo}
    if np.random.random() < 0.30:
        name = np.random.choice(["outline", "shadow", "gradient", "outline_shadow"], p=[0.35, 0.30, 0.15, 0.20])
        p.update(_effect(name, size, bg, text))
    if block:
        p["size"] = int(np.random.uniform(14, 26))
        p["indent"] = bool(np.random.choice([True, False], p=[0.6, 0.4]))
        if "stroke" in p:
            p["stroke"] = max(1, int(p["size"] * np.random.uniform(0.04, 0.10)))
    return p


def _bright_on_dark():
    u = np.random.uniform
    for _ in range(50):
        kind = np.random.choice(["black", "navy", "grey", "muted"], p=[0.30, 0.25, 0.20, 0.25])
        if kind == "black":
            bg = hsl(u(0, 360), u(0, 0.2), u(0, 0.06))
        elif kind == "navy":
            bg = hsl(u(205, 250), u(0.4, 0.9), u(0.08, 0.22))
        elif kind == "grey":
            bg = hsl(0, 0.0, u(0.08, 0.25))
        else:
            bg = hsl(u(0, 360), u(0.1, 0.4), u(0.08, 0.25))
        if np.random.random() < 0.6:
            fg = hsl(0, 0.0, u(0.9, 1.0))
        else:
            fg = hsl(u(0, 360), u(0.2, 0.9), u(0.82, 0.94))
        if contrast(bg, fg) >= 7.0:
            return to_hex(bg), to_hex(fg)
    return "#000000", "#FFFFFF"


def dialogue_style():
    """Look of one game-dialogue line: often bright text on a dark box, with an outline or a shadow."""
    size = int(np.random.uniform(12, 31))
    spacing = np.random.uniform(0, 0.08)
    if np.random.random() < 0.65:
        bg, text = _bright_on_dark()
    else:
        bg, text = str(np.random.choice(PAPER)), str(np.random.choice(INK))
    p = {"size": size, "spacing": spacing, "bg": bg, "text": text, "photo": False}
    if np.random.random() < 0.60:
        name = str(np.random.choice(["outline", "shadow", "outline_shadow"], p=[0.40, 0.30, 0.30]))
        p.update(_effect(name, size, bg, text))
    return p
