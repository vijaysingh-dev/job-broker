"""D-06: recursive character splitter.

Split at the coarsest separator that makes pieces fit (paragraph, then line, sentence, word, character), then
merge neighbouring pieces back into chunks up to chunk_size, carrying up to `overlap` characters of whole pieces
from the end of one chunk into the start of the next.

Length is in characters. For tokens, measure each piece with a tokenizer instead of len(), so chunk_size
matches the embedding model's limit. The structure stays the same, but it's slower because of the tokenizer.
"""

from collections import deque

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def split_text(text: str, chunk_size: int, overlap: int = 0, separators: list[str] | None = None) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    pieces = _split(text, chunk_size, DEFAULT_SEPARATORS if separators is None else separators)
    return _merge(pieces, chunk_size, overlap)


def _split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text else []
    if not separators or separators[0] == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    separator, finer = separators[0], separators[1:]
    if separator not in text:
        return _split(text, chunk_size, finer)

    parts = text.split(separator)
    pieces = []
    for i, part in enumerate(parts):
        if i < len(parts) - 1:
            part += separator
        if len(part) <= chunk_size:
            if part:
                pieces.append(part)
        else:
            pieces.extend(_split(part, chunk_size, finer))
    return pieces


def _merge(pieces: list[str], chunk_size: int, overlap: int) -> list[str]:
    chunks, window, size = [], deque(), 0
    for piece in pieces:
        if window and size + len(piece) > chunk_size:
            chunks.append("".join(window))
            while window and (size > overlap or size + len(piece) > chunk_size):
                size -= len(window.popleft())
        window.append(piece)
        size += len(piece)
    if window:
        chunks.append("".join(window))
    return [chunk.strip() for chunk in chunks if chunk.strip()]


if __name__ == "__main__":
    import sys

    text = open(sys.argv[1]).read() if len(sys.argv) > 1 else "Para one. Short.\n\nPara two is here.\nNew line."
    for i, chunk in enumerate(split_text(text, 40, 10)):
        print(f"[{i}] {len(chunk):3d} {chunk!r}")
