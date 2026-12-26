# <img src="assets/logo.png" width="40" align="top" alt=""> honmono-ocr

[![PyPI](https://img.shields.io/pypi/v/honmono-ocr)](https://pypi.org/project/honmono-ocr/)
[![Models: CC BY-NC-SA 4.0](https://img.shields.io/badge/models-CC%20BY--NC--SA%204.0-a32020)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Demo on Hugging Face](https://img.shields.io/badge/demo-Hugging%20Face-ffcc4d)](https://huggingface.co/spaces/eridgd/honmono-ocr-demo)

English | [日本語](README.ja.md)

Small Japanese OCR models that read lines of printed text, vertical or horizontal, on your own device. They are fine-tuned from
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)'s PP-OCRv6 small and tiny, mainly for books.

The [blog post](https://erd.is/blog/japanese-book-ocr/) explains how they were trained and compares them with other Japanese OCR.

**The models are free for non-commercial use** (CC BY-NC-SA 4.0). The code is Apache-2.0. See [License](#license).

| model | file size, FP32 / INT8 | test-set book lines fully right, FP32 / INT8 | download |
|---|---:|---:|---|
| **small** | 15.9 MB / 4.2 MB | 87.3 % / 87.2 % | [honmono-ocr-small](https://huggingface.co/eridgd/honmono-ocr-small) |
| **tiny** | 4.8 MB / 1.3 MB | 82.3 % / 82.0 % | [honmono-ocr-tiny](https://huggingface.co/eridgd/honmono-ocr-tiny) |

## Use

```
pip install honmono-ocr
```

```python
from honmono_ocr import LineReader

reader = LineReader("small")                      # or "tiny"; downloads the model once
print(reader.read("examples/horizontal.png"))     # したが未だ參りません。
print(reader.read("examples/vertical.png"))       # 高尾もおじやと打連て、
```

![Horizontal example line](examples/horizontal.png)

`read` takes a file path, a PIL image or an OpenCV (BGR) array holding **one line of text**. Tall crops are taken as vertical.
Pass `vertical=True` for short vertical lines, which can be as wide as they are tall.

From the command line: `honmono-ocr examples/vertical.png --size tiny`

Each model comes as three files: FP32, INT8 and FP16. The package uses **FP32**, the most accurate. **INT8** is the smallest
and runs at the same speed. It is the one to use in phone and web apps, where download size matters:
`LineReader("small", precision="int8")`. It gets 0.1 (small) to 0.3 (tiny) points fewer book lines fully right. Its text differs
from FP32's on about 2 % (small) and 4.5 % (tiny) of lines. FP16 isn't recommended. It was slower than both in the
[speed test](#speed).

## Results

| model | books, lines fully right | books, CER | magazines, lines fully right | magazines, CER |
|---|---:|---:|---:|---:|
| **honmono small** | **87.32 %** | **2.01 %** | **25.00 %** | **7.30 %** |
| PP-OCRv6 small, as released | 41.00 % | 19.22 % | 6.03 % | 15.96 % |
| **honmono tiny** | **82.28 %** | **2.93 %** | **22.63 %** | **7.84 %** |
| PP-OCRv6 tiny, as released | 21.52 % | 51.28 % | 0.33 % | 62.08 % |

CER is the character error rate: total edits divided by total characters, so lower is better. A line counts as right only
if every character is.

- **PP-OCRv6 tiny has no hiragana or katakana in its character list,** so its row shows what the released model does on
  Japanese, not a model built for it. PP-OCRv6 small has both.
- **Books** (14,819 lines): 14,328 lines from 380 scanned books and 491 street-photo crops. No text line from these books
  was used in training. At least 424 computer-made training lines used a page of one of them as background, and at
  least one training line comes from a photo that also supplies test crops.
- **Magazines** (12,000 lines): a Meiji-era magazine the models never trained on. We also used it to compare recipes during
  development. Many of its transcriptions use modern kanji where the page prints old ones, and copying the page counts
  as an error there.
- **Tiny is the better of two training runs** that differ only in the random seed.
- **Rotation:** in the honmono rows, crops marked horizontal but more than 1.5 times taller than wide are turned before
  reading. In the PP-OCRv6 rows they aren't. This affects under 1 % of book lines.

The table uses the FP32 files. The test set is [honmono-ocr-test](https://huggingface.co/datasets/eridgd/honmono-ocr-test). To score a model yourself:

```
git clone https://github.com/eridgd/honmono-ocr && cd honmono-ocr
pip install ".[eval]"
python eval/evaluate.py --size small --set books      # or --size tiny, --set kindai (the magazines)
```

The script reads each line on its own, so its figures can differ from the table by up to 0.2 points. Its exact scores are in
[TRAINING.md](TRAINING.md#scores-from-the-script).

### Speed

| model | Pixel 10 Pro | MacBook Air M2 |
|---|---:|---:|
| **small** | 33 ms | 17 ms |
| **tiny** | 8.1 ms | 3.7 ms |

Average time per line with the FP32 files, over 500 book and magazine lines. The test called ONNX Runtime 1.27.0 directly
on 4 CPU cores, one line at a time. The time includes preparing the image and decoding the text. It doesn't include finding
the lines on a page.

- **INT8** ran at the same speed as FP32 on both devices.
- **FP16** was slower on both. Small took 49 ms on the Pixel and 19 ms on the MacBook. The FP16 files ran with
  some of ONNX Runtime's optimizations off, because small's doesn't load with all of them on.
- **The Python package** took about 20 ms (small) and 5 ms (tiny) per line on the same MacBook, which was in use at the
  time. That is with FP32 or INT8. FP16 was slightly slower.

## Limits

- **One line at a time.** The models read a cropped line, not a page. You need a separate line finder, such as
  [PP-OCRv6 tiny detection](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det) or
  [small detection](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det). Its crops affect the result.
- **Mostly prewar books.** Most real training and test lines come from scanned books, mostly prewar. The scores say
  little about modern books.
- **A fixed set of 7,854 characters.** Characters outside it can't be read. Of 395 old kanji forms we checked, 74 are
  missing, and the models often write the modern form instead. The test set leaves out lines with characters outside
  the dictionary (658 library lines), which favors these models.
- **Blank crops can produce text.** Drop empty crops before reading.
- **Printed text only.** We haven't tested handwriting or cursive script (くずし字).

## Training

[TRAINING.md](TRAINING.md) explains the recipe, and [training/](training) has the code. The training images aren't included.
[DATA.md](DATA.md) lists every data source and its terms, including some whose terms are limited or unclear.

## License

- **Code:** Apache-2.0, see [LICENSE](LICENSE).
- **Models:** the models are free for non-commercial use under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): credit honmono-ocr, and if you share a
modified version, use the same license. For commercial use, write to support@honmono.app.
- **Base models:** PP-OCRv6 by the PaddlePaddle Authors, Apache-2.0. See [NOTICE](NOTICE).
- **Name and logo:** the honmono name and logo aren't covered by these licenses.

To cite the project, use [CITATION.cff](CITATION.cff).
