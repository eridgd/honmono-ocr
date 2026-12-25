"""Background crops for computer-rendered lines: scanned book pages (50%), textures (25%), drawn paper (25%)."""

from pathlib import Path

import cv2
import numpy as np
from common import RAW, test_books
from style import rgb

MIN_CONTRAST, MAX_SPREAD = 80, 60  # grey levels; keeps the text readable


def drawn_paper(h, w, rng):
    """A pale two-color gradient with noise."""
    hue, sat = rng.integers(15, 50, 2), rng.integers(8, 50, 2)
    val = rng.integers(220, 250, 2)
    tx = np.broadcast_to(np.linspace(0, 1, w, dtype=np.float32)[None, :], (h, w))
    ty = np.broadcast_to(np.linspace(0, 1, h, dtype=np.float32)[:, None], (h, w))
    t = [tx, ty, (tx + ty) / 2][rng.integers(3)]
    hsv = np.stack([a + (float(b) - a) * t for a, b in (hue, sat, val)], -1)
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    img = np.clip(img + rng.normal(0, rng.uniform(2, 10), (h, w, 3)), 0, 255).astype(np.uint8)
    if rng.random() < 0.4:  # fibres
        k = int(rng.integers(3, 9)) | 1
        fibre = cv2.GaussianBlur(rng.normal(0, 6, (h, w)).astype(np.float32), (k, k), 0)
        img = np.clip(img + fibre[..., None], 0, 255).astype(np.uint8)
    return img


def paper_tone(img, rng):
    """Shift a texture towards pale yellow-brown."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    target, blend = rng.uniform(15, 45), rng.uniform(0.4, 0.85)
    hsv[..., 0] = (1 - blend) * hsv[..., 0] + blend * target
    hsv[..., 1] *= rng.uniform(0.35, 0.80)
    hsv[..., 2] = np.maximum(hsv[..., 2], rng.uniform(170, 210))
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def random_crop(img, h, w, rng):
    scale = min(2.0, max(1.0, h / img.shape[0], w / img.shape[1]))
    if scale > 1:
        size = (max(w, int(img.shape[1] * scale)), max(h, int(img.shape[0] * scale)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
    y, x = rng.integers(0, img.shape[0] - h + 1), rng.integers(0, img.shape[1] - w + 1)
    return img[y:y + h, x:x + w]


class Backgrounds:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        pages = sorted((RAW / "ndl_ndlocr").glob("*/*/img/*.jpg"))
        self.files = {
            "page": [p for p in pages if p.parent.parent.name not in test_books()],  # never a test-book page
            "texture": sorted((RAW / "dtd" / "images").glob("*/*.jpg")),
        }

    def _one(self, kind, h, w):
        if kind == "paper" or not self.files[kind]:
            return drawn_paper(h, w, self.rng)
        path: Path = self.files[kind][self.rng.integers(len(self.files[kind]))]
        crop = random_crop(cv2.imread(str(path)), h, w, self.rng)
        return paper_tone(crop, self.rng) if kind == "texture" else crop

    def sample(self, h, w, text_color):
        r, g, b = rgb(text_color)
        ink = 0.299 * r + 0.587 * g + 0.114 * b
        kind = self.rng.choice(["page", "texture", "paper"], p=[0.50, 0.25, 0.25])
        for _ in range(5):
            crop = self._one(kind, h, w)
            grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if kind == "paper" or (abs(grey.mean() - ink) >= MIN_CONTRAST and grey.std() <= MAX_SPREAD):
                return crop
        return drawn_paper(h, w, self.rng)
