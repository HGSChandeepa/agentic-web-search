from __future__ import annotations

import asyncio

import httpx
import pytest

from agentic_search import SearchEngine, SearchProviderError, SearchRequest

from .conftest import FakeWeb, OverlapReranker

QUERY = "How does cross-encoder reranking improve RAG retrieval accuracy?"


def run_search(settings, web: FakeWeb, request: SearchRequest, reranker=None):
    async def go():
        client = httpx.AsyncClient(transport=httpx.MockTransport(web))
        async with SearchEngine(settings, http_client=client, reranker=reranker or OverlapReranker()) as engine:
            response = await engine.search(request)
        await client.aclose()
        return response

    return asyncio.run(go())


def test_basic_mode_ranks_snippets_without_fetching(settings, fake_web):
    response = run_search(settings, fake_web, SearchRequest(query=QUERY, mode="basic"))

    assert response.mode == "basic"
    assert response.sources, response.warnings
    top = response.sources[0]
    assert top.url == "https://rerank.example/guide"
    assert top.id == 1
    assert top.content_kind == "snippet"
    assert top.passages == []
    assert top.published_date == "2026-03-01"
    assert all(s.score >= 0 for s in response.sources)
    assert "bread.example" not in {s.domain for s in response.sources}
    assert response.context.startswith("[1] Cross-encoder reranking explained\nURL: https://rerank.example/guide")
    assert "rerank.example" not in fake_web.calls
    assert "ftp://files.example/data" not in {s.url for s in response.sources}
    assert any("google" in w for w in response.warnings)
    assert response.queries_used == [QUERY]


def test_advanced_mode_reads_pages_and_selects_passages(settings, fake_web):
    request = SearchRequest(query=QUERY, mode="advanced", max_context_chars=4000)
    response = run_search(settings, fake_web, request)

    assert len(response.queries_used) == 2, "the keyword-only variant should be searched too"
    urls = [s.url for s in response.sources]
    assert urls[0] in {"https://rerank.example/guide", "https://papers.example/rerank.pdf"}
    assert "https://rerank.example/guide" in urls
    assert "https://bread.example/sourdough" not in urls

    guide = next(s for s in response.sources if s.url == "https://rerank.example/guide")
    assert guide.content_kind == "html"
    assert guide.published_date == "2026-03-01", "the search engine date beats the page's copyright year"
    assert guide.passages
    assert "cross-encoder" in guide.passages[0].text.lower()
    assert "Home | Blog" not in response.context, "navigation should be stripped"
    assert len(response.context) <= request.max_context_chars

    if fake_web.pdf is not None:
        pdf = next(s for s in response.sources if s.url.endswith(".pdf"))
        assert pdf.content_kind == "pdf"
        assert "reranker" in pdf.passages[0].text

    assert response.stats.pages_failed >= 1, "the 404 page counts as failed"
    assert any("slow page" in w for w in response.warnings)
    assert response.timings_ms["fetch_ms"] < 5000, "the deadline must cut off the 30s page"
    assert {"search_ms", "fetch_ms", "rank_ms", "total_ms"} <= response.timings_ms.keys()


def test_second_search_is_served_from_cache(settings):
    web = FakeWeb()
    request = SearchRequest(query=QUERY, mode="advanced")
    first = run_search(settings, web, request)
    calls_after_first = web.calls.copy()
    second = run_search(settings, web, request)

    assert second.stats.pages_from_cache >= 2
    assert web.calls["localhost"] == calls_after_first["localhost"], "search results should be cached"
    assert web.calls["rerank.example"] == calls_after_first["rerank.example"], "pages should be cached"
    assert [s.url for s in second.sources] == [s.url for s in first.sources]

    no_cache = run_search(settings, web, request.model_copy(update={"use_cache": False}))
    assert no_cache.stats.pages_from_cache == 0
    assert web.calls["rerank.example"] > calls_after_first["rerank.example"]


def test_context_respects_small_budget(settings, fake_web):
    request = SearchRequest(query=QUERY, mode="advanced", max_context_chars=500)
    response = run_search(settings, fake_web, request)
    assert response.sources
    assert len(response.context) <= 500


def test_domain_filters(settings, fake_web):
    only = run_search(
        settings, fake_web, SearchRequest(query=QUERY, include_domains=["https://www.rerank.example/"], min_score=-100)
    )
    assert {s.domain for s in only.sources} == {"rerank.example"}
    assert all("site:rerank.example" in q for q in only.queries_used)

    without = run_search(
        settings, fake_web, SearchRequest(query=QUERY, exclude_domains=["rerank.example"], min_score=-100)
    )
    assert "rerank.example" not in {s.domain for s in without.sources}


def test_low_relevance_returns_closest_matches_with_warning(settings, fake_web):
    response = run_search(settings, fake_web, SearchRequest(query=QUERY, min_score=50))
    assert 0 < len(response.sources) <= 3
    assert any("min_score" in w for w in response.warnings)


def test_searxng_down_raises_clear_error(settings):
    with pytest.raises(SearchProviderError, match="Could not connect to SearXNG"):
        run_search(settings, FakeWeb(searxng_down=True), SearchRequest(query=QUERY))


def test_searxng_json_disabled_raises_clear_error(settings):
    with pytest.raises(SearchProviderError, match="formats"):
        run_search(settings, FakeWeb(searxng_status=403), SearchRequest(query=QUERY))


def test_search_accepts_plain_string_and_overrides(settings, fake_web):
    async def go():
        client = httpx.AsyncClient(transport=httpx.MockTransport(fake_web))
        async with SearchEngine(settings, http_client=client, reranker=OverlapReranker()) as engine:
            by_string = await engine.search(QUERY, max_results=1)
            by_override = await engine.search(SearchRequest(query=QUERY), max_results=2)
        await client.aclose()
        return by_string, by_override

    by_string, by_override = asyncio.run(go())
    assert len(by_string.sources) == 1
    assert len(by_override.sources) <= 2
    with pytest.raises(ValueError):
        asyncio.run(SearchEngine(settings).search(SearchRequest(query=QUERY), max_results=999))
