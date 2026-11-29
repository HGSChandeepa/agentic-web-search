"""Cheap ranking steps that run before (and around) the cross-encoder."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .providers import SearchHit
from .urls import normalize_url

_WORD = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


@dataclass
class Candidate:
    """A unique URL after merging the results of every query."""

    title: str
    url: str
    snippet: str
    engines: list[str] = field(default_factory=list)
    published_date: str | None = None
    rank: int = 0
    fused_score: float = 0.0


def reciprocal_rank_fusion(result_lists: list[list[SearchHit]], k: int = 60) -> list[Candidate]:
    """Merge ranked lists: a URL near the top of several lists ends up first.

    Each appearance adds 1 / (k + position). Metadata from different lists is
    combined (all engines, the longest snippet, any published date).
    """
    merged: dict[str, Candidate] = {}
    for hits in result_lists:
        for position, hit in enumerate(hits):
            key = normalize_url(hit.url)
            candidate = merged.get(key)
            if candidate is None:
                candidate = Candidate(
                    title=hit.title,
                    url=hit.url,
                    snippet=hit.snippet,
                    published_date=hit.published_date,
                )
                merged[key] = candidate
            candidate.fused_score += 1.0 / (k + position + 1)
            if len(hit.snippet) > len(candidate.snippet):
                candidate.snippet = hit.snippet
            candidate.published_date = candidate.published_date or hit.published_date
            for engine in hit.engines:
                if engine not in candidate.engines:
                    candidate.engines.append(engine)

    ranked = sorted(merged.values(), key=lambda c: c.fused_score, reverse=True)
    for rank, candidate in enumerate(ranked):
        candidate.rank = rank
    return ranked


def search_rank_bonus(rank: int, weight: float) -> float:
    """Small tie-breaking bonus that favours what the search engines ranked highly."""
    return weight / (1 + rank)


class BM25:
    """Okapi BM25 keyword scoring, used to cut hundreds of chunks down to the best few dozen."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens = [Counter(tokenize(d)) for d in documents]
        self.doc_lengths = [sum(c.values()) for c in self.doc_tokens]
        self.avg_length = (sum(self.doc_lengths) / len(documents)) if documents else 0.0
        doc_freq: Counter[str] = Counter()
        for counts in self.doc_tokens:
            doc_freq.update(counts.keys())
        n = len(documents)
        self.idf = {term: math.log((n - df + 0.5) / (df + 0.5) + 1.0) for term, df in doc_freq.items()}

    def scores(self, query: str) -> list[float]:
        terms = set(tokenize(query))
        results: list[float] = []
        for counts, length in zip(self.doc_tokens, self.doc_lengths):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length) if self.avg_length else self.k1
            for term in terms:
                tf = counts.get(term)
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            results.append(score)
        return results


def dedupe_key(text: str) -> str:
    return " ".join(tokenize(text))


def shingles(text: str, size: int = 5) -> set[tuple[str, ...]]:
    tokens = tokenize(text)
    if len(tokens) < size:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def drop_near_duplicates(texts: list[str], threshold: float = 0.7) -> list[int]:
    """Indices of texts to keep. Earlier texts win, so pass them best-first."""
    kept: list[int] = []
    kept_shingles: list[set[tuple[str, ...]]] = []
    for index, text in enumerate(texts):
        current = shingles(text)
        duplicate = False
        for other in kept_shingles:
            union = len(current | other)
            if union and len(current & other) / union >= threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(index)
            kept_shingles.append(current)
    return kept
