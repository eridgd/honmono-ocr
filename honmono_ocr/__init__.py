"""honmono-ocr: read one line of printed Japanese from an image."""

from honmono_ocr.reader import LineReader
from honmono_ocr.text import normalize

__all__ = ["LineReader", "normalize"]
__version__ = "1.0.0"
