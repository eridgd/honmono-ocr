# Training honmono-ocr v1

honmono-ocr reads one line of printed Japanese at a time. This page shows how to train its two models, **small** and **tiny**.

Each model is a single training run of 30 epochs (for tiny we did this twice, with different seeds, and kept the better one). It starts from PaddleOCR's PP-OCRv6 model of the same size and trains on
582,972 lines. Of these, 322,498 are cut from published datasets, mostly book scans, and 260,474 are drawn by the scripts here.
Both sizes use the same data and settings; only the model part of the config differs.

The training images and the fonts aren't included, so you download the sources and build the lines yourself. Your models
won't be identical to the released ones: see [What will differ](#what-will-differ).

All code is in [`training/`](training). Run every command from the root of this repository.

## Requirements

- Linux, Python 3.12, `git`, `curl` and `unzip`.
- One NVIDIA GPU. We used an RTX A6000. Our short test runs held about 15 GB of GPU memory for small and 9 GB for tiny.
- About 46 GB of downloads: 27 GB by script and 19 GB of ICDAR MLT files that you fetch yourself.
- About 110 GB of disk space with the downloads, unpacked files, images, environments and every checkpoint of both sizes.
- Two Python environments, because we ran the data scripts and PaddlePaddle with different package versions:

```
python3.12 -m venv .venv-data
.venv-data/bin/pip install -r training/requirements-data.txt

python3.12 -m venv .venv-train
.venv-train/bin/pip install paddlepaddle-gpu==3.3.1 \
    -i https://www.paddlepaddle.org.cn/packages/stable/cu126/ --extra-index-url https://pypi.org/simple
.venv-train/bin/pip install -r training/requirements-train.txt
```

## 1. Get the data

```
sh training/get_data.sh
```

This downloads the National Diet Library (NDL) data, the textures, CC-100 and the PP-OCRv6 weights. It also fetches PaddleOCR
at commit `b03f464` and applies [`paddleocr.patch`](training/paddleocr.patch), so that the model trains on lines at their real
width and validation runs on width-sorted batches too.

You have to fetch two things yourself.

**ICDAR MLT** needs a free account at <https://rrc.cvc.uab.es>. Get the training and validation sets of
[MLT 2017](https://rrc.cvc.uab.es/?ch=8), and from [MLT 2019](https://rrc.cvc.uab.es/?ch=15) the training images (parts 1 and 2),
their ground truth and the synthetic Japanese set. Unpack them like this:

```
data/raw/icdar2017_mlt/train/                        images and gt_img_*.txt together
data/raw/icdar2017_mlt/val/                          images and gt_img_*.txt together
data/raw/icdar2019_mlt/train/ImagesPart1/            images
data/raw/icdar2019_mlt/train/ImagesPart2/            images
data/raw/icdar2019_mlt/train/                        tr_img_*.txt
data/raw/icdar2019_mlt/synth_japanese/Japanese/      images and .txt files together
```

**Fonts.** Put the 75 files listed in [`fonts.csv`](training/assets/fonts.csv) in `data/fonts/`, under the names given there. The
list has each font's checksum, the license we found and, for 64 of them, where we got it. For six files we found no license. The
scripts name missing fonts and go on without them.

**Check the terms for your own use.** [DATA.md](DATA.md) lists them all. Some are limited or unclear. For example, no license is
granted over the CC-100 text, and the texture dataset is offered for research purposes.

## 2. Cut the lines from the datasets

```
.venv-data/bin/python training/build_real.py
```

| list in `data/lists/` | lines | contents |
|---|---:|---|
| `real_short` | 232,960 | lines up to 480 px wide at a height of 48 px |
| `real_long` | 89,538 | wider lines, from NDL books only |
| `val_real_short` | 13,280 | validation |
| `val_real_long` | 6,053 | validation |

In `real_short`, 161,046 lines come from NDL books and 71,914 from ICDAR MLT. Despite the list's name, 62,670 of the MLT lines
aren't photos: they come from its synthetic set, which is computer-made scene text.

**The test set is defined per book and per photo, and is excluded:**

- Every line of the 380 NDL test books in [`test_books.txt`](training/assets/test_books.txt) is left out of training and validation.
- MLT is divided by photo. Crops that are pixel-identical to a test crop are left out as well. The same photo can be in both
  MLT 2017 and MLT 2019, and this check misses it if the crops differ at all.
- The Modern Magazine dataset from CODH (近代雑誌, "Kindai") is never trained on. No script here reads it.

## 3. Build the computer-rendered lines

```
.venv-data/bin/python training/build_text.py aozora wiki cc100
.venv-data/bin/python training/build_synthetic.py
.venv-data/bin/python training/build_edges.py
```

| list in `data/lists/` | lines | contents |
|---|---:|---|
| `book_flat` | 66,247 | book-style lines on a plain background |
| `book_background` | 28,268 | book-style lines on scanned pages, textures or drawn paper |
| `rare_kanji` | 14,673 | book-style lines with an uncommon kanji |
| `kanji_drill` | 19,286 | short lines that cover 7,003 of the dictionary's kanji |
| `punctuation_drill` | 15,000 | short lines with and without punctuation |
| `game_dialogue` | 100,000 | game-dialogue style: horizontal, often light text on a dark box |
| `edge` | 17,000 | lines with something at the edge, such as a printed rule or part of the next line |
| **all training lines, with step 2** | **582,972** | |

The text comes from Aozora Bunko, Japanese Wikipedia (1 November 2023) and CC-100, which is web text; `book_background` uses
only the first two. Its backgrounds are scanned NDL pages, the Describable Textures Dataset and drawn paper.
Vertical lines are stored turned 90 degrees counter-clockwise. For a quick test, add `--scale 0.01` to the last two commands.

## 4. Train

```
.venv-train/bin/python PaddleOCR/tools/train.py -c training/configs/small.yml
.venv-train/bin/python PaddleOCR/tools/train.py -c training/configs/tiny.yml
```

On one RTX A6000, small took about 11.5 hours and tiny about 10.3 hours. The main settings, the same for both:

| setting | value |
|---|---|
| length | 30 epochs of 7,288 steps, 80 lines per step, seed 2048 |
| optimizer | Adam, learning rate 3e-4, 2 warm-up epochs, cosine decay, L2 3e-5, gradient norm clipped at 3.0 |
| loss | CTC + 0.3 × NRTR; the NRTR part is used in training only |
| input | height 48 px, real width up to 960 px; wider lines are squeezed |
| augmentation | PaddleOCR's `RecAug` |
| precision | mixed 16-bit (O2) |

Every 1,000 steps the run reads the validation lines and keeps the best model as `best_accuracy`. For both released models the
best one came in epoch 30, with 86.24 % (small) and 78.25 % (tiny) of the validation lines fully right.

If a run stops, add `-o Global.checkpoints=./data/models/small/latest` to continue from the last saved epoch.

## 5. Export

```
.venv-train/bin/python training/export_onnx.py small data/models/small/best_accuracy data/models/small/onnx
.venv-train/bin/python training/export_onnx.py tiny data/models/tiny/best_accuracy data/models/tiny/onnx
```

This writes `fp32.onnx`, `fp16.onnx` and `int8.onnx`. In the INT8 file only the weights are 8-bit; the model still calculates in
floating point. The FP16 file of small needs ONNX Runtime's graph optimization set to basic (`ORT_ENABLE_BASIC`).

To score your models on the test set, use a third environment, so that the packages above stay as they are:

```
python3.12 -m venv .venv-eval
.venv-eval/bin/pip install ".[eval]"
.venv-eval/bin/python eval/evaluate.py --size small --precision fp32 --model data/models/small/onnx/fp32.onnx
.venv-eval/bin/python eval/evaluate.py --size tiny --precision fp32 --model data/models/tiny/onnx/fp32.onnx
```

## What will differ

**The same as for the released models:** the real training and validation lines, the number of rendered lines of each kind, the
model, loss, optimizer, schedule, seed, batch size and augmentation settings, and the export steps.

**Not the same:**

- **The rendered images.** They follow the same recipe, but the texts, fonts, colors and wear are drawn again. The released
  models' lines were made with several versions of the scripts; here one version makes them all.
- **The backgrounds.** For the released models, at least 424 rendered lines used a page of a test book as background. No text
  line of a test book was used. These scripts leave the test books out of the backgrounds too.
- **The order of the lines and the random augmentation.** GPU training isn't exactly repeatable either.

The [README](README.md#results) has the released models' scores for comparison. They were measured with the FP32 files.

### Scores from the script

`eval/evaluate.py` gives slightly different figures from the README's table. It reads each line on its own, while the published
run read them in padded groups and squeezed very long lines. It uses the FP32 file unless you pass `--precision`. For the
released models, lines fully right:

| | books, FP32 | books, FP16 | magazines, FP16 |
|---|---:|---:|---:|
| small | 87.31 % | 87.30 % | 25.04 % |
| tiny | 82.12 % | 82.11 % | 22.64 % |

The magazines have been scored this way with the FP16 files only. The INT8 files haven't been scored this way.

## License

The code is under Apache-2.0. The released models are under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). They start from PP-OCRv6 by the PaddlePaddle Authors
([PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), Apache-2.0); see [NOTICE](NOTICE).
