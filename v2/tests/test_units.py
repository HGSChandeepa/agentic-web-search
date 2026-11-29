from __future__ import annotations

import time

import pytest

from agentic_search.cache import Cache
from agentic_search.chunking import chunk_text
from agentic_search.config import Settings
from agentic_search.extract import extract_html, extract_pdf
from agentic_search.models import SearchRequest, normalize_domain
from agentic_search.providers import SearchHit
from agentic_search.query import build_queries, keyword_variant
from agentic_search.ranking import BM25, drop_near_duplicates, reciprocal_rank_fusion
from agentic_search.urls import domain_matches, normalize_url

from .conftest import PDF_TEXT, RERANK_ARTICLE, make_pdf_bytes

LONG_TEXT = "\n".join(
    " ".join(f"Sentence {p}.{s} talks about topic number {p} in some detail." for s in range(6))
    for p in range(12)
)


class TestChunking:
    def test_chunks_respect_size_and_keep_words_whole(self):
        chunks = chunk_text(LONG_TEXT, chunk_size=300, overlap=80)
        assert len(chunks) > 5
        assert all(len(c) <= 300 for c in chunks)
        words = set(LONG_TEXT.split())
        assert all(w in words for c in chunks for w in c.split())

    def test_consecutive_chunks_overlap(self):
        chunks = chunk_text(LONG_TEXT, chunk_size=300, overlap=80)
        shared = sum(1 for a, b in zip(chunks, chunks[1:]) if b.split("\n")[0] in a)
        assert shared == len(chunks) - 1, "each chunk starts with the last sentence of the previous one"

    def test_no_overlap_means_no_repeated_text(self):
        chunks = chunk_text(LONG_TEXT, chunk_size=300, overlap=0)
        assert sum(len(c.split()) for c in chunks) == len(LONG_TEXT.split())

    def test_drops_tiny_fragments_but_keeps_short_documents(self):
        chunks = chunk_text("Menu\n\n" + "word " * 50, chunk_size=100, overlap=10)
        assert chunks and "Menu" not in chunks
        assert chunk_text("Just a few words.") == ["Just a few words."]
        assert chunk_text("") == []

    def test_very_long_word_is_split(self):
        chunks = chunk_text("x" * 2500, chunk_size=1000, overlap=0, min_words=1)
        assert [len(c) for c in chunks] == [1000, 1000, 500]

    def test_rejects_bad_overlap(self):
        with pytest.raises(ValueError):
            chunk_text("text", chunk_size=100, overlap=100)


class TestQuery:
    def test_keyword_variant(self):
        assert keyword_variant("How does cross-encoder reranking improve RAG accuracy?") == (
            "cross-encoder reranking improve RAG accuracy"
        )
        assert keyword_variant("python asyncio") is None
        assert keyword_variant("what is it") is None

    def test_build_queries_basic_and_advanced(self):
        basic = SearchRequest(query="What is BM25?", extra_queries=["BM25 ranking", "what is bm25?"])
        assert build_queries(basic) == ["What is BM25?", "BM25 ranking"]
        advanced = SearchRequest(query="How do vector databases index embeddings?", mode="advanced")
        assert build_queries(advanced) == [
            "How do vector databases index embeddings?",
            "vector databases index embeddings",
        ]
        no_expand = advanced.model_copy(update={"auto_expand_query": False})
        assert build_queries(no_expand) == ["How do vector databases index embeddings?"]

    def test_include_domains_become_site_queries(self):
        request = SearchRequest(query="asyncio tutorial", include_domains=["docs.python.org", "realpython.com"])
        assert build_queries(request) == [
            "asyncio tutorial site:docs.python.org",
            "asyncio tutorial site:realpython.com",
        ]


class TestUrls:
    def test_normalize_url_merges_trivial_differences(self):
        assert normalize_url("http://www.Example.com/a/?utm_source=x&id=1#top") == normalize_url(
            "https://example.com/a?id=1"
        )
        assert normalize_url("https://example.com/a?id=1") != normalize_url("https://example.com/a?id=2")

    def test_domain_matching_includes_subdomains_only(self):
        assert domain_matches("https://docs.python.org/3/", ["python.org"])
        assert not domain_matches("https://notpython.org/", ["python.org"])
        assert normalize_domain("https://WWW.Python.org/about") == "python.org"


class TestRanking:
    def test_rrf_prefers_urls_found_by_several_queries(self):
        a = [SearchHit("A", "https://a.com"), SearchHit("B", "https://b.com", engines=["x"])]
        b = [SearchHit("B", "https://www.b.com/", snippet="longer snippet", engines=["y"]), SearchHit("C", "https://c.com")]
        fused = reciprocal_rank_fusion([a, b])
        assert [c.url for c in fused][0] == "https://b.com"
        assert fused[0].engines == ["x", "y"] and fused[0].snippet == "longer snippet"
        assert [c.rank for c in fused] == [0, 1, 2]

    def test_bm25_scores_matching_documents_higher(self):
        bm25 = BM25(["the cat sat", "dogs bark loudly", "a cat and a dog"])
        scores = bm25.scores("cat")
        assert scores[0] > 0 and scores[2] > 0 and scores[1] == 0
        assert BM25([]).scores("x") == []

    def test_near_duplicates_are_dropped(self):
        base = "cross encoders read the query and the passage together for better relevance scores"
        texts = [base, base + " today", "something completely different about bread baking and ovens"]
        assert drop_near_duplicates(texts) == [0, 2]


class TestCache:
    def test_set_get_and_expiry(self, tmp_path):
        cache = Cache(tmp_path / "c.sqlite3")
        key = Cache.make_key("ns", "a", 1)
        cache.set(key, {"x": [1, 2]}, ttl=60)
        assert cache.get(key) == {"x": [1, 2]}
        assert cache.get(Cache.make_key("ns", "a", 2)) is None
        cache.close()
        reopened = Cache(tmp_path / "c.sqlite3")
        assert reopened.get(key) == {"x": [1, 2]}, "entries survive a restart"
        reopened.close()

    def test_expired_entries_are_not_returned(self, tmp_path):
        cache = Cache(tmp_path / "c.sqlite3")
        cache.set("k", "v", ttl=0.05)
        time.sleep(0.1)
        assert cache.get("k") is None
        cache.close()

    def test_disabled_cache_is_a_no_op(self, tmp_path):
        cache = Cache(tmp_path / "c.sqlite3", enabled=False)
        cache.set("k", "v", ttl=60)
        assert cache.get("k") is None


class TestExtract:
    def test_html_extraction_drops_boilerplate_and_keeps_metadata(self):
        doc = extract_html(RERANK_ARTICLE.encode(), "https://rerank.example/guide")
        assert doc is not None and doc.kind == "html"
        assert "cross-encoder reranker reads the query" in doc.text
        assert "Home | Blog" not in doc.text
        assert doc.title == "Cross-encoder reranking explained"

    def test_repeated_extraction_gives_the_same_text(self):
        first = extract_html(RERANK_ARTICLE, "https://rerank.example/guide")
        second = extract_html(RERANK_ARTICLE, "https://rerank.example/guide")
        assert first.text == second.text

    def test_empty_html_returns_none(self):
        assert extract_html("<html><body></body></html>", "https://e.com") is None

    def test_pdf_extraction(self):
        data = make_pdf_bytes(PDF_TEXT)
        if data is None:
            pytest.skip("pymupdf not installed, cannot build a test PDF")
        doc = extract_pdf(data)
        assert doc is not None and doc.kind == "pdf"
        assert "cross-encoder reranker improves retrieval" in doc.text
        assert "\n" not in doc.text.strip(), "line breaks inside a paragraph are re-joined"

    def test_broken_pdf_returns_none(self):
        assert extract_pdf(b"%PDF-1.4 garbage") is None


class TestSettings:
    def test_env_overrides(self, monkeypatch):
        monkeypatch.setenv("AGENTIC_SEARCH_FETCH_DEADLINE", "2.5")
        monkeypatch.setenv("AGENTIC_SEARCH_CACHE_ENABLED", "false")
        monkeypatch.setenv("AGENTIC_SEARCH_PREFILTER_TOP_K", "40")
        settings = Settings.from_env(searxng_url="http://search:8080")
        assert settings.fetch_deadline == 2.5
        assert settings.cache_enabled is False
        assert settings.prefilter_top_k == 40
        assert settings.searxng_url == "http://search:8080"

    def test_invalid_values_are_rejected(self, monkeypatch):
        monkeypatch.setenv("AGENTIC_SEARCH_CACHE_ENABLED", "maybe")
        with pytest.raises(ValueError, match="AGENTIC_SEARCH_CACHE_ENABLED"):
            Settings.from_env()
        with pytest.raises(ValueError):
            Settings(chunk_size=100, chunk_overlap=100)


class TestRequestValidation:
    def test_query_is_cleaned_and_validated(self):
        assert SearchRequest(query="  hello   world ").query == "hello world"
        with pytest.raises(ValueError):
            SearchRequest(query="   ")
        with pytest.raises(ValueError):
            SearchRequest(query="x", mode="deep")
        with pytest.raises(ValueError):
            SearchRequest(query="x", unknown_field=1)
        with pytest.raises(ValueError):
            SearchRequest(query="x", extra_queries=["a", "b", "c", "d", "e"])
