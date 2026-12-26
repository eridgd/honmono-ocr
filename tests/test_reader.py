import inspect

import cv2
import numpy as np
import pytest
from PIL import Image

from honmono_ocr import normalize
from honmono_ocr.reader import LineReader, decode, load_characters, load_image, orient, prepare


def test_dictionary_gives_7856_classes():
    characters = load_characters()
    assert len(characters) == 7856
    assert characters[0] == "" and characters[-1] == " "
    assert all(len(c) == 1 for c in characters[1:])


def test_normalize_keeps_ellipsis_and_folds_width():
    assert normalize("ＡＢ１２…‥") == "AB12…‥"
    assert normalize("カ゛") != "" and "\ue000" not in normalize("……")


def test_decode_merges_repeats_and_drops_blanks():
    steps = np.eye(4, dtype=np.float32)[[0, 1, 1, 0, 1, 2, 2, 3]]
    assert decode(steps, ["", "あ", "い", "…"]) == "ああい…"


def test_vertical_line_turns_counter_clockwise():
    column = np.zeros((100, 20, 3), np.uint8)
    column[:10] = 255  # top of the column: the first character
    turned = orient(column, vertical=True)
    assert turned.shape == (20, 100, 3)
    assert turned[:, :10].min() == 255  # the first character is now on the left


@pytest.mark.parametrize("height, width, vertical, rotated, turns", [
    (20, 20, True, False, True),     # one-character vertical line: only the flag can tell
    (20, 20, None, False, False),
    (100, 20, None, False, True),    # tall crop, direction unknown
    (100, 20, False, False, True),   # word printed sideways
    (30, 20, False, False, False),   # exactly 1.5: left alone
    (20, 100, True, True, False),    # already turned by the caller
])
def test_when_crops_are_turned(height, width, vertical, rotated, turns):
    crop = np.arange(height * width * 3, dtype=np.uint32).astype(np.uint8).reshape(height, width, 3)
    out = orient(crop, vertical, rotated)
    np.testing.assert_array_equal(out, np.rot90(crop) if turns else crop)


def test_all_image_types_give_the_same_pixels(tmp_path):
    bgr = np.random.default_rng(0).integers(0, 256, (48, 90, 3), np.uint8)
    path = tmp_path / "line.png"
    cv2.imwrite(str(path), bgr)
    for image in (bgr, path, str(path), Image.fromarray(bgr[:, :, ::-1])):
        np.testing.assert_array_equal(load_image(image), bgr)


def test_model_input_shape_and_range():
    x = prepare(np.full((96, 3000, 3), 255, np.uint8))
    assert x.shape == (1, 3, 48, 1500) and x.dtype == np.float32
    assert x.min() == x.max() == 1.0


def test_bad_images_are_refused():
    for bad in (np.zeros((0, 5, 3), np.uint8), np.zeros((5, 5, 4), np.uint8), np.zeros((5, 5, 3), np.float32)):
        with pytest.raises(ValueError):
            load_image(bad)


def test_transparent_images_are_put_on_white(tmp_path):
    image = Image.new("RGBA", (30, 10), (0, 0, 0, 0))
    image.putpixel((5, 5), (0, 0, 0, 255))
    image.save(tmp_path / "line.png")
    for source in (image, tmp_path / "line.png"):
        pixels = load_image(source)
        assert pixels[0, 0].tolist() == [255, 255, 255] and pixels[5, 5].tolist() == [0, 0, 0]


def test_fp32_is_the_default():
    assert inspect.signature(LineReader).parameters["precision"].default == "fp32"


def test_fp32_is_the_command_line_default(monkeypatch):
    import honmono_ocr.__main__ as command_line

    made = []

    class Reader:
        def __init__(self, size, precision):
            made.append((size, precision))

        def read(self, path, vertical=None):
            return ""

    monkeypatch.setattr(command_line, "LineReader", Reader)
    monkeypatch.setattr("sys.argv", ["honmono-ocr", "line.png"])
    command_line.main()
    assert made == [("small", "fp32")]
