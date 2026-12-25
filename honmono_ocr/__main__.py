"""Command line: honmono-ocr line.jpg [more.jpg ...]"""

import argparse

from honmono_ocr.reader import PRECISIONS, SIZES, LineReader


def main() -> None:
    parser = argparse.ArgumentParser(prog="honmono-ocr", description="Read single lines of printed Japanese.")
    parser.add_argument("images", nargs="+", help="image files, one text line each")
    parser.add_argument("--size", choices=SIZES, default="small")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp16")
    parser.add_argument("--vertical", action="store_true", help="the text runs top to bottom")
    args = parser.parse_args()
    reader = LineReader(args.size, args.precision)
    for path in args.images:
        print(reader.read(path, vertical=args.vertical or None))


if __name__ == "__main__":
    main()
