# <img src="assets/logo.png" width="40" align="top" alt=""> honmono-ocr

[![PyPI](https://img.shields.io/pypi/v/honmono-ocr)](https://pypi.org/project/honmono-ocr/)
[![Models: CC BY-NC-SA 4.0](https://img.shields.io/badge/models-CC%20BY--NC--SA%204.0-a32020)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Demo on Hugging Face](https://img.shields.io/badge/demo-Hugging%20Face-ffcc4d)](https://huggingface.co/spaces/eridgd/honmono-ocr-demo)

English | [日本語](README.ja.md)

Small Japanese OCR models that read lines of printed text, vertical or horizontal, on your own device. They are fine-tuned from
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)'s PP-OCRv6 small and tiny, mainly for books.

**The models are free for non-commercial use** (CC BY-NC-SA 4.0). The code is Apache-2.0. See [License](#license).

| model | file size (FP16) | test-set book lines fully right | download |
|---|---:|---:|---|
| **small** | 8.0 MB | 87.3 % | [honmono-ocr-small](https://huggingface.co/eridgd/honmono-ocr-small) |
| **tiny** | 2.4 MB | 82.3 % | [honmono-ocr-tiny](https://huggingface.co/eridgd/honmono-ocr-tiny) |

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
