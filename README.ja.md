# <img src="assets/logo.png" width="40" align="top" alt=""> honmono-ocr

[![PyPI](https://img.shields.io/pypi/v/honmono-ocr)](https://pypi.org/project/honmono-ocr/)
[![モデル: CC BY-NC-SA 4.0](https://img.shields.io/badge/%E3%83%A2%E3%83%87%E3%83%AB-CC%20BY--NC--SA%204.0-a32020)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.ja)
[![デモ（Hugging Face）](https://img.shields.io/badge/%E3%83%87%E3%83%A2-Hugging%20Face-ffcc4d)](https://huggingface.co/spaces/eridgd/honmono-ocr-demo)

[English](README.md) | 日本語

honmono-ocrは、日本語の印刷文字を行単位で認識する軽量OCRモデルです。縦書き・横書きの両方に対応し、ローカル環境で動作します。[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)のPP-OCRv6 smallおよびtinyをベースに、主に書籍向けにファインチューニングしています。

学習方法やほかの日本語OCRとの比較は、[ブログ記事（英語）](https://erd.is/blog/japanese-book-ocr/)で紹介しています。

**モデルは非営利目的に限り無料で利用できます**（CC BY-NC-SA 4.0）。コードはApache-2.0です。詳しくは[ライセンス](#ライセンス)をご覧ください。

| モデル | ファイルサイズ（FP32 / INT8） | 書籍データでの行正解率（FP32 / INT8） | ダウンロード |
|---|---:|---:|---|
| **small** | 15.9 MB / 4.2 MB | 87.3% / 87.2% | [honmono-ocr-small](https://huggingface.co/eridgd/honmono-ocr-small) |
| **tiny** | 4.8 MB / 1.3 MB | 82.3% / 82.0% | [honmono-ocr-tiny](https://huggingface.co/eridgd/honmono-ocr-tiny) |

行正解率は、1行のすべての文字を正しく認識できた行の割合です。

## 使い方

```
pip install honmono-ocr
```

```python
from honmono_ocr import LineReader

reader = LineReader("small")                      # または"tiny"（初回のみダウンロード）
print(reader.read("examples/horizontal.png"))     # したが未だ參りません。
print(reader.read("examples/vertical.png"))       # 高尾もおじやと打連て、
```

![横書きの行の例](examples/horizontal.png)

`read`には、**1行分の文字画像**をファイルパス、PIL画像、またはOpenCV形式（BGR）の配列で渡します。縦長の画像は自動的に縦書きとして処理されます。文字数が少なく縦横比が1に近い縦書き画像では、`vertical=True`を指定してください。

コマンドラインからも利用できます: `honmono-ocr examples/vertical.png --size tiny`

各モデルには、FP32・INT8・FP16の3種類のファイルがあります。標準では、行正解率が最も高い**FP32**を使用します。**INT8**はファイルサイズが最も小さく、速度はFP32と同じです。ダウンロードサイズが重要になるスマートフォンアプリやWebアプリには、INT8をおすすめします: `LineReader("small", precision="int8")`。INT8では、書籍データでの行正解率がFP32より0.1ポイント（small）から0.3ポイント（tiny）低くなります。また、約2%（small）・約4.5%（tiny）の行で、認識結果がFP32と異なります。FP16はおすすめしません。[処理速度](#処理速度)の測定で、FP32・INT8のどちらよりも遅かったためです。

## 評価結果

| モデル | 書籍・行正解率 | 書籍・CER | 雑誌・行正解率 | 雑誌・CER |
|---|---:|---:|---:|---:|
| **honmono small** | **87.32%** | **2.01%** | **25.00%** | **7.30%** |
| PP-OCRv6 small（公開版） | 41.00% | 19.22% | 6.03% | 15.96% |
| **honmono tiny** | **82.28%** | **2.93%** | **22.63%** | **7.84%** |
| PP-OCRv6 tiny（公開版） | 21.52% | 51.28% | 0.33% | 62.08% |

CER（文字誤り率）は、編集距離の合計を正解の総文字数で割った値です。小さいほど認識精度が高いことを示します。

- **PP-OCRv6 tinyの文字辞書には、ひらがなとカタカナが含まれていません。** そのため、この行の数値は公開版をそのまま日本語に使った場合の結果であり、日本語向けのモデルとの比較ではありません。PP-OCRv6 smallの辞書にはどちらも含まれています。
- **書籍**（14,819行）: 書籍380冊のスキャン画像から抽出した14,328行と、街中で撮影された写真から切り出した491行です。これらの書籍の文字行は学習に使っていません。ただし、学習用の合成画像のうち少なくとも424行では、これらの書籍のページを背景に使用しています。また、学習データの少なくとも1行は、テストデータの切り出し元と同じ写真から抽出したものです。
- **雑誌**（12,000行）: 学習に使っていない明治期の雑誌です。開発中に学習方法を比較する際にも使用しました。紙面が旧字体でも正解データは新字体になっている箇所が多く、その場合は紙面どおりに認識しても誤りと数えられます。
- **tiny**は、乱数シードだけを変えた2回の学習のうち、結果が良かったほうです。
- **回転処理:** honmonoの評価では、横書きとされた画像のうち縦が横の1.5倍を超えるものを回転してから認識しています。PP-OCRv6の評価では回転していません。影響を受けるのは書籍データの1%未満です。

表の数値はFP32モデルでの評価結果です。テストセットは[honmono-ocr-test](https://huggingface.co/datasets/eridgd/honmono-ocr-test)で公開しています。次の手順で評価できます。

```
git clone https://github.com/eridgd/honmono-ocr && cd honmono-ocr
pip install ".[eval]"
python eval/evaluate.py --size small --set books      # --size tiny、--set kindai（雑誌）も指定できます
```

スクリプトでは1行ずつ推論するため、評価結果は表の数値と最大0.2ポイント異なります。スクリプトでの正確な数値は[TRAINING.md](TRAINING.md#scores-from-the-script)（英語）にあります。

### 処理速度

| モデル | Pixel 10 Pro | MacBook Air（M2） |
|---|---:|---:|
| **small** | 33 ms | 17 ms |
| **tiny** | 8.1 ms | 3.7 ms |

FP32ファイルでの、1行あたりの平均処理時間です。書籍と雑誌の500行を使い、ONNX Runtime 1.27.0を直接呼び出して、CPU 4コアで1行ずつ処理しました。画像の前処理と文字列へのデコードにかかる時間を含みます。ページから行を検出する時間は含みません。

- **INT8**の速度は、どちらの端末でもFP32と同じでした。
- **FP16**は、どちらの端末でもFP32より低速でした。smallでは、Pixel 10 Proで49 ms、MacBook Airで19 msでした。なお、FP16はONNX Runtimeの最適化を一部無効にして測定しました。すべて有効にすると、smallのFP16ファイルを読み込めないためです。
- **Pythonパッケージ**で同じ行を処理すると、同じMacBook Airで1行あたり約20 ms（small）、約5 ms（tiny）でした。FP32とINT8での値で、測定中はほかの作業にも使用していました。FP16はこれよりやや低速でした。

## 制限事項

- **行単位の認識のみです。** 入力はページ全体ではなく、1行ごとに切り出した画像です。行の検出には、[PP-OCRv6 tiny detection](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det)や[small detection](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det)などのモデルが別途必要です。認識結果は切り出し方の影響を受けます。
- **データの中心は戦前の書籍です。** 学習データの実画像とテストデータの多くは、主に戦前の書籍のスキャン画像です。この評価結果から、現代の書籍での認識精度はほとんど判断できません。
- **認識できる文字は7,854種類です。** 文字辞書に含まれない文字は出力できません。調査した旧字体395字のうち74字は辞書になく、新字体で出力されることがよくあります。テストセットからは、辞書にない文字を含む行（国立国会図書館の資料で658行）を除外しているため、評価結果は本モデルに有利なものとなっています。
- **空白の画像でも文字を出力することがあります。** 文字のない画像は事前に除外してください。
- **対象は印刷文字のみです。** 手書き文字とくずし字では評価していません。

## 学習

学習方法は[TRAINING.md](TRAINING.md)（英語）、コードは[training/](training)にあります。学習用の画像は含まれていません。使用したデータとその利用条件は[DATA.md](DATA.md)（英語）にまとめています。利用条件に制約があるものや、明確でないものも含まれます。

## ライセンス

- **コード:** Apache-2.0（[LICENSE](LICENSE)）
- **モデル:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.ja)。非営利目的に限り無料で利用できます。利用の際はhonmono-ocrのクレジットを表示し、改変したモデルを公開・配布する場合は同じライセンスを適用してください。商用利用をご希望の場合は、support@honmono.app までご連絡ください。
- **元のモデル:** PP-OCRv6（PaddlePaddle Authors、Apache-2.0）。[NOTICE](NOTICE)をご覧ください。
- **名称とロゴ:** honmonoの名称とロゴは、上記のライセンスの対象外です。

ライセンスについては、英語の原文が優先します。

引用には[CITATION.cff](CITATION.cff)をお使いください。
