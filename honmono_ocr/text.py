"""Text normalization used for the training labels, the output and the scores."""

import unicodedata

# NFKC would turn … into ... and ‥ into .. so both are swapped for private-use characters while it runs.
_KEEP = {"\u2026": "\ue000", "\u2025": "\ue001"}


def normalize(text: str) -> str:
    """NFKC, with the ellipsis characters … and ‥ kept as they are."""
    for char, stand_in in _KEEP.items():
        text = text.replace(char, stand_in)
    text = unicodedata.normalize("NFKC", text)
    for char, stand_in in _KEEP.items():
        text = text.replace(stand_in, char)
    return text
