"""Turn one request into the list of search queries sent to SearXNG."""

from __future__ import annotations

import re

from .models import SearchRequest

MAX_SEARCHES = 8
MAX_SITE_DOMAINS = 5

_QUESTION_WORDS = {
    "how", "what", "why", "when", "where", "which", "who", "whom", "whose",
    "does", "do", "did", "is", "are", "was", "were", "can", "could", "should",
    "would", "will", "explain", "tell", "me", "please",
}
_STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "with", "by",
    "it", "its", "this", "that", "these", "those", "be", "been", "about", "i",
    "you", "we", "they", "my", "your", "our", "there", "than", "then", "into",
}
_TOKEN = re.compile(r"[\w][\w\-+.#]*", re.UNICODE)


def keyword_variant(query: str) -> str | None:
    """A keyword-only version of a natural-language question, or None if it adds nothing.

    "How does cross-encoder reranking improve RAG accuracy?" becomes
    "cross-encoder reranking improve RAG accuracy". Search engines treat the two
    differently, so searching both finds more good pages at no extra cost.
    """
    tokens = [t.rstrip(".") for t in _TOKEN.findall(query)]
    kept = [t for t in tokens if t and t.lower() not in _QUESTION_WORDS | _STOPWORDS]
    if len(kept) < 2 or len(kept) == len(tokens):
        return None
    variant = " ".join(kept)
    return None if variant.lower() == query.lower() else variant


def build_queries(request: SearchRequest) -> list[str]:
    """Main query first, then extra and automatic variants, de-duplicated."""
    queries: list[str] = []
    seen: set[str] = set()

    def add(q: str) -> None:
        key = q.lower()
        if key not in seen:
            seen.add(key)
            queries.append(q)

    add(request.query)
    for extra in request.extra_queries:
        add(extra)
    if request.mode == "advanced" and request.auto_expand_query:
        variant = keyword_variant(request.query)
        if variant:
            add(variant)

    if request.include_domains:
        domains = request.include_domains[:MAX_SITE_DOMAINS]
        site_queries = [f"{q} site:{d}" for q in queries for d in domains]
        return site_queries[:MAX_SEARCHES]
    return queries[:MAX_SEARCHES]
