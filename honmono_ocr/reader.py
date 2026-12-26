"""Line reader: one cropped line image in, its text out."""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import Union

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from honmono_ocr.text import normalize

SIZES = ("small", "tiny")
PRECISIONS = ("fp32", "int8", "fp16")
REPO = "eridgd/honmono-ocr-{size}"
FILE = "honmono-ocr-{size}-{precision}.onnx"
DICTIONARY = Path(__file__).with_name("jp_dict.txt")

HEIGHT = 48
SIDEWAYS_RATIO = 1.5  # a crop more than this many times taller than wide is turned before reading

ImageLike = Union[str, PathLike, Image.Image, np.ndarray]


def load_characters(path: str | PathLike = DICTIONARY) -> list[str]:
    """The model's 7,856 output classes: blank, the dictionary in file order, space."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    if lines[-1] == "":
        lines.pop()
    return ["", *lines, " "]


def load_image(image: ImageLike) -> np.ndarray:
    """A path, PIL image or BGR/greyscale array (as from cv2.imread) as a BGR array."""
    if isinstance(image, (str, PathLike)):
        with Image.open(image) as opened:
            image = ImageOps.exif_transpose(opened)
            image.load()
    if isinstance(image, Image.Image):
        if "A" in image.getbands() or "transparency" in image.info:  # put transparent images on white
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        return np.asarray(image.convert("RGB"))[:, :, ::-1]
    if image.dtype != np.uint8 or image.ndim not in (2, 3) or 0 in image.shape:
        raise ValueError("expected a non-empty uint8 image, H x W or H x W x 3 (BGR)")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] != 3:
        raise ValueError("expected 3 channels in BGR order")
    return image


def orient(image: np.ndarray, vertical: bool | None = None, rotated: bool = False) -> np.ndarray:
    """Turn a line so that its text runs left to right.

    Vertical lines are turned 90 degrees counter-clockwise. So is any other crop more than 1.5 times taller than
    wide: that is either a vertical line or a word printed sideways.
    """
    if rotated:
        return image
    height, width = image.shape[:2]
    if vertical or height > SIDEWAYS_RATIO * width:
        return np.ascontiguousarray(np.rot90(image))
    return image


def prepare(image: np.ndarray) -> np.ndarray:
    """Model input: [1, 3, 48, W], BGR, values from -1 to 1, at the line's full width."""
    height, width = image.shape[:2]
    new_width = max(1, int(round(width * HEIGHT / height)))
    x = cv2.resize(image, (new_width, HEIGHT)).astype(np.float32).transpose(2, 0, 1) / 255.0
    return ((x - 0.5) / 0.5)[None]


def decode(probabilities: np.ndarray, characters: list[str]) -> str:
    """Greedy CTC decoding: best class per step, repeats merged, blanks (class 0) dropped."""
    best = probabilities.argmax(-1)
    keep = (best != 0) & np.concatenate(([True], best[1:] != best[:-1]))
    return normalize("".join(characters[i] for i in best[keep]))


class LineReader:
    """Reads single lines of printed Japanese.

    size: "small" (more accurate) or "tiny" (smaller).
    precision: "fp32" (most accurate), "int8" (smallest file, as fast as FP32; for phone and web apps), or "fp16" (not
        recommended: as accurate as FP32 but slower).
    model: path to a local .onnx file. Without it, the file is downloaded from Hugging Face once and cached.
    """

    def __init__(self, size: str = "small", precision: str = "fp32", *, model: str | PathLike | None = None,
                 threads: int = 0):
        if model is None:
            if size not in SIZES or precision not in PRECISIONS:
                raise ValueError(f"size must be one of {SIZES} and precision one of {PRECISIONS}")
            from huggingface_hub import hf_hub_download

            model = hf_hub_download(REPO.format(size=size), FILE.format(size=size, precision=precision))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # On some ONNX Runtime versions (seen on 1.27) the small FP16 file fails to load at higher levels. This level is
        # safe for every file.
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        # INT8 files store small weights but compute in float: expand the weights once, at load time.
        options.add_session_config_entry("session.disable_quant_qdq", "1")
        self._session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        self._characters = load_characters()

    def read(self, image: ImageLike, vertical: bool | None = None, *, rotated: bool = False) -> str:
        """Text of one line.

        image: a path, a PIL image, or a BGR array as returned by cv2.imread. One line only, cut as it is on the page.
        vertical: True if the text runs top to bottom. If you don't know, leave it out: tall crops are taken as
            vertical. Set it for short vertical lines, which can be as wide as they are tall.
        rotated: True if you have already turned the crop so that its text runs left to right.
        """
        line = orient(load_image(image), vertical, rotated)
        probabilities = self._session.run(None, {self._input: prepare(line)})[0][0]
        return decode(probabilities, self._characters)
