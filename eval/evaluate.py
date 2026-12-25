"""Score a honmono-ocr model on the public test set.

    pip install ".[eval]"          (from a clone of the repository)
    python eval/evaluate.py --size small --set books
    python eval/evaluate.py --size tiny --set kindai

Prints line accuracy (share of lines with every character right) and character error rate (total edit distance divided
by total reference length). Runs on the CPU.
"""

import argparse
import io
import os
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image
from rapidfuzz.distance import Levenshtein

from honmono_ocr import LineReader, normalize
from honmono_ocr.reader import PRECISIONS, SIZES

DATASET = "eridgd/honmono-ocr-test"
FILE = "{name}/test-00000-of-00001.parquet"
reader = None


def start(size: str, precision: str, model: str | None) -> None:
    global reader
    reader = LineReader(size, precision, model=model, threads=1)


def score(row: dict) -> tuple[int, int, bool]:
    """Edits, reference length, and whether the line is exactly right."""
    # Vertical lines are stored already turned, so only lines marked horizontal go through the rotation rule.
    image = Image.open(io.BytesIO(row["image"]["bytes"]))
    predicted = reader.read(image, vertical=row["vertical"], rotated=row["vertical"]).strip()
    expected = normalize(row["text"]).strip()
    return Levenshtein.distance(expected, predicted), len(expected), expected == predicted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", choices=SIZES, default="small")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp16")
    parser.add_argument("--set", choices=("books", "kindai"), default="books")
    parser.add_argument("--model", help="local .onnx file to use instead of the published one")
    parser.add_argument("--data", help="local .parquet file to use instead of the published one")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    data = args.data or hf_hub_download(DATASET, FILE.format(name=args.set), repo_type="dataset")
    rows = pq.read_table(data, columns=["image", "text", "vertical"]).to_pylist()
    with ProcessPoolExecutor(args.workers, initializer=start, initargs=(args.size, args.precision, args.model)) as pool:
        results = list(pool.map(score, rows, chunksize=32))
    edits, length, exact = (sum(column) for column in zip(*results))
    print(f"{args.size} {args.precision}, {args.set}: {len(rows):,} lines, "
          f"line accuracy {100 * exact / len(rows):.2f} %, CER {100 * edits / length:.2f} %")


if __name__ == "__main__":
    main()
