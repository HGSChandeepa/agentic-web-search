from __future__ import annotations

import asyncio
import json
from collections import Counter

import httpx
import pytest

from agentic_search.config import Settings
from agentic_search.ranking import tokenize

RERANK_ARTICLE = """
<html><head><title>Cross-encoder reranking explained</title></head><body>
<nav>Home | Blog | About | Contact</nav>
<article>
<h1>Cross-encoder reranking explained</h1>
<p>A cross-encoder reranker reads the query and a candidate passage together in a single
transformer pass. Because every query word can attend to every passage word, the reranker
scores relevance far more accurately than comparing two separately computed embeddings.</p>
<p>In a retrieval augmented generation (RAG) pipeline, a fast first stage such as BM25 or a
bi-encoder retrieves around one hundred candidates. The cross-encoder then reranks those
candidates, and only the best few passages are given to the language model.</p>
<p>Benchmarks show that adding cross-encoder reranking improves retrieval accuracy for RAG,
often raising the precision of the top results by ten points or more, at the cost of extra
latency for every candidate that is scored.</p>
</article>
<footer>Copyright 2026. All rights reserved.</footer>
</body></html>
"""

COOKING_ARTICLE = """
<html><head><title>How to bake sourdough bread</title></head><body><article>
<h1>How to bake sourdough bread</h1>
<p>Feed your starter the night before baking so that it is active and bubbly in the morning.
Mix flour and water and let the dough rest for an hour before adding salt.</p>
<p>Stretch and fold the dough every thirty minutes for the first two hours, then let it rise
until it has grown by about half. Shape it gently and proof it in the fridge overnight.</p>
<p>Bake in a preheated Dutch oven at a high temperature, first with the lid on and then with
the lid off, until the crust is deep brown and the loaf sounds hollow when tapped.</p>
</article></body></html>
"""

SEARXNG_RESULTS = [
    {
        "title": "Cross-encoder reranking explained",
        "url": "https://rerank.example/guide",
        "content": "How a cross-encoder reranker improves RAG retrieval accuracy.",
        "engines": ["duckduckgo", "brave"],
        "publishedDate": "2026-03-01T10:00:00",
    },
    {
        "title": "How to bake sourdough bread",
        "url": "https://bread.example/sourdough",
        "content": "Feed your starter, stretch and fold, bake in a Dutch oven.",
        "engines": ["bing"],
    },
    {
        "title": "Reranking paper",
        "url": "https://papers.example/rerank.pdf",
        "content": "A PDF about reranking.",
        "engines": ["arxiv"],
    },
    {"title": "Broken link", "url": "https://missing.example/page", "content": "", "engines": ["bing"]},
    {"title": "Very slow site", "url": "https://slow.example/page", "content": "slow", "engines": ["bing"]},
    {"title": "Not a web page", "url": "ftp://files.example/data", "content": "", "engines": ["bing"]},
]


def make_pdf_bytes(text: str) -> bytes | None:
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf
        except ImportError:
            return None
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


PDF_TEXT = (
    "Reranking with cross-encoders. We study how a cross-encoder reranker improves retrieval "
    "accuracy in RAG systems. The reranker scores each query and passage pair jointly, which "
    "raises precision of the top retrieved passages compared with embedding similarity alone."
)


class FakeWeb:
    """An httpx transport that plays SearXNG plus a few web sites."""

    def __init__(self, searxng_status: int = 200, searxng_down: bool = False) -> None:
        self.searxng_status = searxng_status
        self.searxng_down = searxng_down
        self.calls: Counter[str] = Counter()
        self.pdf = make_pdf_bytes(PDF_TEXT)

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        self.calls[host] += 1
        if host == "localhost":
            if self.searxng_down:
                raise httpx.ConnectError("connection refused", request=request)
            if self.searxng_status != 200:
                return httpx.Response(self.searxng_status, request=request)
            query = request.url.params.get("q", "")
            results = SEARXNG_RESULTS
            if "site:" in query:
                site = query.split("site:", 1)[1].split()[0]
                results = [r for r in results if site in r["url"]]
            body = {"query": query, "results": results, "unresponsive_engines": [["google", "timeout"]]}
            return httpx.Response(200, content=json.dumps(body), headers={"content-type": "application/json"})
        if host == "rerank.example":
            return _html(RERANK_ARTICLE, request)
        if host == "bread.example":
            return _html(COOKING_ARTICLE, request)
        if host == "papers.example":
            if self.pdf is None:
                return httpx.Response(404, request=request)
            return httpx.Response(200, content=self.pdf, headers={"content-type": "application/pdf"}, request=request)
        if host == "slow.example":
            await asyncio.sleep(30)
            return _html(RERANK_ARTICLE, request)
        return httpx.Response(404, request=request)


def _html(text: str, request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200, content=text.encode("utf-8"), headers={"content-type": "text/html; charset=utf-8"}, request=request
    )


class OverlapReranker:
    """Deterministic stand-in for the cross-encoder: shared words minus 2."""

    loaded = True

    def __init__(self) -> None:
        self.calls = 0

    async def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls += 1
        terms = set(tokenize(query))
        return [float(len(terms & set(tokenize(p))) - 2) for p in passages]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        searxng_url="http://localhost:8080",
        cache_path=str(tmp_path / "cache.sqlite3"),
        fetch_deadline=1.0,
        fetch_timeout=5.0,
        http2=False,
    )


@pytest.fixture
def fake_web() -> FakeWeb:
    return FakeWeb()
