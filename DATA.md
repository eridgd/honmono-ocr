# Data and software sources

We checked these terms on the publishers' own pages on 25 December 2026. For ICDAR RRC-MLT, we
checked the license after signing in to its portal. Listing a source doesn't mean its publisher endorses
this project. None of this data is included in the repository, apart from the two example lines in `examples/`, which come from
National Diet Library books 903714 and 943058.

**Some sources have limited or unclear terms:** the synthetic scene text, CC-100, the texture dataset and a few fonts. They are
marked in bold below.

## Models and data

| Source | Used for | License or terms | Link | Credit |
|---|---|---|---|---|
| PP-OCRv6 tiny and small recognition models | starting weights | Apache-2.0 | [tiny](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec), [small](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec) | Copyright (c) 2016 PaddlePaddle Authors |
| NDL Lab OCR dataset, part 1 | training and test lines | Public Domain Mark 1.0 | [repository](https://github.com/ndl-lab/pdmocrdataset-part1) | None required. Source: National Diet Library, Japan. Edited by us; the original is free to reuse. |
| NDL Lab OCR dataset, part 2 (NDLOCR training data) | training and test lines, page backgrounds | Public Domain Mark 1.0 | [repository](https://github.com/ndl-lab/pdmocrdataset-part2) | As for part 1 |
| NDL Lab one-line OCR dataset | training and test lines | Public domain ("No Copyright" notice) | [license](https://github.com/ndl-lab/ocr-ndloneline/blob/main/LICENSE) | None required. Source: National Diet Library, Japan. |
| ICDAR RRC-MLT 2017 and 2019, photos | training and test lines | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), stated on the download pages, which need a free account | [2017](https://rrc.cvc.uab.es/?ch=8), [2019](https://rrc.cvc.uab.es/?ch=15) | N. Nayef et al., [ICDAR 2017](https://doi.org/10.1109/ICDAR.2017.237) and [ICDAR 2019](https://doi.org/10.1109/ICDAR.2019.00254). Changes: cropped to single lines. |
| Synthetic Japanese scene text linked from MLT 2019 | 62,670 training lines | **No license found for the images.** The authors' repository has an MIT license worded for its software. | [E2E-MLT](https://github.com/MichalBusta/E2E-MLT) | M. Bušta, Y. Patel, J. Matas, *E2E-MLT* |
| Aozora Bunko, through the `aozorabunko-clean` dataset | text for computer-rendered training lines | Works whose copyright has expired: free to use under Aozora's rules. The dataset is labelled CC BY 4.0 and says it leaves out works not marked public domain. | [Aozora rules](https://www.aozora.gr.jp/guide/kijyunn.html), [dataset](https://huggingface.co/datasets/globis-university/aozorabunko-clean) | 青空文庫 (Aozora Bunko); globis-university/aozorabunko-clean |
| Japanese Wikipedia, 1 November 2023 | text for computer-rendered training lines | CC BY-SA 4.0 and GFDL, under the Wikimedia terms in force on that date. The Hugging Face copy is labelled CC BY-SA 3.0 and GFDL. | [Wikimedia terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use), [dataset](https://huggingface.co/datasets/wikimedia/wikipedia) | Wikipedia contributors, [ja.wikipedia.org](https://ja.wikipedia.org/) |
| CC-100, Japanese | text for computer-rendered training lines | **No license is granted over the text.** The publisher claims no rights in preparing it. Built from Common Crawl, whose terms say crawled content may carry its owners' own terms. | [CC-100](https://data.statmt.org/cc-100/), [Common Crawl terms](https://commoncrawl.org/terms-of-use) | Conneau et al., ACL 2020; Wenzek et al., LREC 2020 |
| Describable Textures Dataset | page backgrounds for rendered lines | **No license stated;** "made available to the computer vision community for research purposes" | [dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/) | Cimpoi et al., *Describing Textures in the Wild*, CVPR 2014 |
| Modern Magazine OCR dataset (近代雑誌OCR学習用データセット) | testing only | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [dataset](https://codh.rois.ac.jp/modern-magazine/dataset/) | 『近代雑誌OCR学習用データセット』（CODH・国語研作成） doi:10.20676/00000415. 提供：[ROIS-DS人文学オープンデータ共同利用センター](https://codh.rois.ac.jp/). Changes: cropped to single lines, text NFKC-normalized, some lines left out. |

## Fonts

The rendered training lines use 75 fonts. [training/assets/fonts.csv](training/assets/fonts.csv) lists each one with the license
we found. Most are under the SIL Open Font License, the IPA Font License or Apache-2.0. Sawarabi Gothic is by mshio, under
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). **We couldn't confirm the terms of four font families:** Hanazono Mincho,
Kiloji, Mikachan and Setofont. For some other fonts the terms come from the author's site, not the font file. Aoyagi Kouzan has
its own terms, which are free and allow commercial use. No font files are included here.

## Software

| Source | Used for | License or terms | Link | Credit |
|---|---|---|---|---|
| ONNX Runtime | running the models | MIT | [license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) | Microsoft Corporation |
| RapidFuzz | scoring | MIT | [license](https://github.com/rapidfuzz/RapidFuzz/blob/main/LICENSE) | Max Bachmann, Adam Cohen |
| opencv-python-headless | image processing | MIT for the package, Apache-2.0 for OpenCV | [licenses](https://github.com/opencv/opencv-python#licensing) | Olli-Pekka Heinisuo; OpenCV |
| NumPy | arrays | BSD-3-Clause | [license](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | NumPy Developers |
| Pillow | image loading | MIT-CMU | [license](https://github.com/python-pillow/Pillow/blob/main/LICENSE) | Secret Labs AB; Fredrik Lundh and contributors; Jeffrey 'Alex' Clark and contributors |
| huggingface_hub | downloads | Apache-2.0 | [license](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE) | Hugging Face |
| pyarrow | reading the test set | Apache-2.0 | [license](https://github.com/apache/arrow/blob/main/LICENSE.txt) | The Apache Software Foundation |
