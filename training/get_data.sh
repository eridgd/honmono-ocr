#!/bin/sh
# Download what can be fetched without an account (about 27 GB). Run from the repository root.
# ICDAR MLT needs a free account and the fonts come from many places: see TRAINING.md.
set -eu
mkdir -p data/raw data/pretrained data/fonts

get() { # url, file
    [ -f "$2" ] || { mkdir -p "$(dirname "$2")"; curl -L --fail -C - -o "$2.part" "$1"; mv "$2.part" "$2"; }
}

NDL=https://lab.ndl.go.jp/dataset
get $NDL/pdm_ocr_dataset/line/tosho_all_linejson.zip data/raw/ndl_pdm1.zip
get $NDL/pdm_ocr_dataset/morpho/ndlocr_xml.zip data/raw/ndl_ndlocr.zip
get $NDL/ocronelinedataset/ocronelinedataset_pdm.zip data/raw/ndl_oneline.zip
get https://raw.githubusercontent.com/ndl-lab/ocr-ndloneline/main/labeldata_pdm.tsv data/raw/ndl_oneline/labeldata_pdm.tsv
for name in ndl_pdm1 ndl_ndlocr ndl_oneline; do
    unzip -q -n data/raw/$name.zip -d data/raw/$name
done

get https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz data/raw/dtd.tar.gz
tar -xzf data/raw/dtd.tar.gz -C data/raw

get https://data.statmt.org/cc-100/ja.txt.xz data/raw/cc100/ja.txt.xz

for size in small tiny; do
    get https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_${size}_rec_pretrained.pdparams \
        data/pretrained/PP-OCRv6_${size}_rec_pretrained.pdparams
done

if [ ! -d PaddleOCR/ppocr ]; then
    git init -q PaddleOCR
    git -C PaddleOCR fetch -q --depth 1 https://github.com/PaddlePaddle/PaddleOCR b03f46425e8ff4442b268ce449e3eef758146cd4
    git -C PaddleOCR checkout -q FETCH_HEAD
    git -C PaddleOCR apply ../training/paddleocr.patch
fi
# Without the patch, training would run but give a different model.
grep -q use_dynamic_train_pool PaddleOCR/ppocr/modeling/backbones/rec_lcnetv4.py || {
    echo "PaddleOCR isn't patched. Remove the PaddleOCR folder and run this again." >&2
    exit 1
}
