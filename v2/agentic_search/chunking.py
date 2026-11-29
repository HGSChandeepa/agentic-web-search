"""Split extracted page text into overlapping, sentence-aligned chunks."""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 150,
    min_words: int = 8,
) -> list[str]:
    """Pack paragraphs and sentences into chunks of at most ``chunk_size`` characters.

    Consecutive chunks share up to ``overlap`` characters of whole sentences, so a
    fact that spans a chunk boundary still appears complete in one of them. Chunks
    with fewer than ``min_words`` words (menus, captions) are dropped unless they
    are the only content.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")

    units = _split_into_units(text, chunk_size)
    chunks: list[str] = []
    current: list[str] = []

    for unit in units:
        if current and _joined_len(current) + 1 + len(unit) > chunk_size:
            chunks.append("\n".join(current))
            current = _overlap_tail(current, overlap)
            while current and _joined_len(current) + 1 + len(unit) > chunk_size:
                current.pop(0)
        current.append(unit)

    if current:
        chunks.append("\n".join(current))

    kept = [c for c in chunks if len(c.split()) >= min_words]
    return kept or chunks[:1]


def _split_into_units(text: str, max_len: int) -> list[str]:
    """Lines are paragraphs; long ones are split by sentence, then by word."""
    units: list[str] = []
    for line in text.splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        if len(line) <= max_len:
            units.append(line)
            continue
        for sentence in _SENTENCE_END.split(line):
            if len(sentence) <= max_len:
                units.append(sentence)
            else:
                units.extend(_split_words(sentence, max_len))
    return units


def _split_words(text: str, max_len: int) -> list[str]:
    pieces: list[str] = []
    current: list[str] = []
    for word in text.split():
        if len(word) > max_len:
            if current:
                pieces.append(" ".join(current))
                current = []
            pieces.extend(word[i : i + max_len] for i in range(0, len(word), max_len))
            continue
        if current and _joined_len(current) + 1 + len(word) > max_len:
            pieces.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _overlap_tail(units: list[str], overlap: int) -> list[str]:
    tail: list[str] = []
    for unit in reversed(units):
        if _joined_len([unit, *tail]) > overlap:
            break
        tail.insert(0, unit)
    return tail


def _joined_len(units: list[str]) -> int:
    return sum(len(u) for u in units) + max(len(units) - 1, 0)
