"""The search pipeline behind both modes.

basic:    search -> merge -> rerank snippets -> select
advanced: search -> merge -> fetch pages (with deadline) -> extract -> chunk
          -> de-duplicate -> BM25 pre-filter -> rerank passages -> select
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import asdict, dataclass

import httpx

from .browser import BrowserRenderer
from .cache import Cache
from .chunking import chunk_text
from .config import Settings
from .extract import ExtractedDocument, extract_html, extract_pdf, extract_text
from .fetch import FetchedPage, FetchError, PageFetcher
from .models import Passage, SearchRequest, SearchResponse, SearchStats, Source
from .providers import SearchHit, SearchProviderError, SearXNGClient
from .query import build_queries
from .ranking import (
    BM25,
    Candidate,
    dedupe_key,
    drop_near_duplicates,
    reciprocal_rank_fusion,
    search_rank_bonus,
)
from .reranker import CrossEncoderReranker, Reranker
from .urls import domain_matches, domain_of, normalize_url

logger = logging.getLogger(__name__)

SOURCE_SEPARATOR = "\n\n---\n\n"
PASSAGE_SEPARATOR = "\n\n"
BASIC_POOL_MIN = 20
LOW_RELEVANCE_FALLBACK = 3
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")


@dataclass
class _Scored:
    candidate: Candidate
    text: str
    score: float
    final: float
    kind: str
    doc: ExtractedDocument | None = None


class SearchEngine:
    """Run searches. Use as ``async with SearchEngine() as engine: await engine.search(...)``."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        reranker: Reranker | None = None,
        cache: Cache | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        s = self.settings
        self._owns_client = http_client is None
        self._client = http_client
        self.reranker = reranker or CrossEncoderReranker(
            s.reranker_model,
            backend=s.reranker_backend,
            device=s.reranker_device,
            batch_size=s.rerank_batch_size,
        )
        self._owns_cache = cache is None
        self.cache = cache
        self._browser: BrowserRenderer | None = None
        self._fetch_slots: asyncio.Semaphore | None = None
        self._started = False

    async def __aenter__(self) -> SearchEngine:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    async def start(self) -> None:
        if self._started:
            return
        s = self.settings
        if self._client is None:
            self._client = _make_http_client(s)
        if self.cache is None:
            self.cache = Cache(s.cache_path, enabled=s.cache_enabled)
        self.searxng = SearXNGClient(s.searxng_url, self._client, timeout=s.search_timeout)
        self.fetcher = PageFetcher(
            self._client,
            timeout=s.fetch_timeout,
            max_html_bytes=s.max_html_bytes,
            max_pdf_bytes=s.max_pdf_bytes,
        )
        if s.browser_fallback:
            self._browser = BrowserRenderer(s.user_agent, timeout=s.browser_timeout)
        self._fetch_slots = asyncio.Semaphore(s.max_concurrent_fetches)
        self._started = True

    async def warmup(self) -> None:
        """Load the reranker model now instead of on the first search."""
        warmup = getattr(self.reranker, "warmup", None)
        if warmup is not None:
            await warmup()

    async def close(self) -> None:
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
        if self._owns_cache and self.cache is not None:
            self.cache.close()
            self.cache = None
        self._started = False

    async def search(self, request: SearchRequest | str, **options: object) -> SearchResponse:
        """Search the web. Accepts a SearchRequest, or a query string plus SearchRequest fields."""
        if isinstance(request, str):
            request = SearchRequest(query=request, **options)
        elif options:
            request = SearchRequest.model_validate({**request.model_dump(), **options})
        await self.start()

        started = time.perf_counter()
        timings: dict[str, float] = {}
        warnings: list[str] = []
        stats = SearchStats()

        queries = build_queries(request)
        result_lists = await self._run_searches(queries, request, warnings)
        candidates = _filter_domains(reciprocal_rank_fusion(result_lists), request)
        stats.search_results = len(candidates)
        timings["search_ms"] = _ms_since(started)

        if not candidates:
            warnings.append("The search returned no usable results. Try different wording or fewer filters.")
            timings["total_ms"] = _ms_since(started)
            return SearchResponse(
                query=request.query,
                mode=request.mode,
                queries_used=queries,
                context="",
                sources=[],
                stats=stats,
                timings_ms=timings,
                warnings=warnings,
            )

        if request.mode == "basic":
            scored = await self._score_snippets(candidates, request, timings)
        else:
            scored = await self._score_pages(candidates, request, stats, timings, warnings)

        sources, context = _select(scored, request, warnings)
        timings["total_ms"] = _ms_since(started)
        return SearchResponse(
            query=request.query,
            mode=request.mode,
            queries_used=queries,
            context=context,
            sources=sources,
            stats=stats,
            timings_ms=timings,
            warnings=warnings,
        )

    # Search

    async def _run_searches(
        self, queries: list[str], request: SearchRequest, warnings: list[str]
    ) -> list[list[SearchHit]]:
        results = await asyncio.gather(
            *(self._search_one(q, request) for q in queries), return_exceptions=True
        )
        lists: list[list[SearchHit]] = []
        errors: list[SearchProviderError] = []
        unresponsive: set[str] = set()
        for result in results:
            if isinstance(result, SearchProviderError):
                errors.append(result)
            elif isinstance(result, BaseException):
                raise result
            else:
                hits, engines_down = result
                lists.append(hits)
                unresponsive.update(engines_down)
        if errors and not lists:
            raise errors[0]
        if errors:
            warnings.append(f"{len(errors)} of {len(queries)} searches failed: {errors[0]}")
        if unresponsive:
            warnings.append("Some search engines did not respond: " + ", ".join(sorted(unresponsive)))
        return lists

    async def _search_one(self, query: str, request: SearchRequest) -> tuple[list[SearchHit], list[str]]:
        key = Cache.make_key(
            "search", query, request.time_range, request.language, request.categories, request.engines
        )
        if request.use_cache:
            cached = self.cache.get(key)
            if cached is not None:
                return [SearchHit(**hit) for hit in cached], []
        page = await self.searxng.search(
            query,
            time_range=request.time_range,
            language=request.language,
            categories=request.categories,
            engines=request.engines,
        )
        if page.hits:
            self.cache.set(key, [asdict(hit) for hit in page.hits], self.settings.search_cache_ttl)
        return page.hits, page.unresponsive_engines

    # Basic mode

    async def _score_snippets(
        self, candidates: list[Candidate], request: SearchRequest, timings: dict[str, float]
    ) -> list[_Scored]:
        started = time.perf_counter()
        pool = candidates[: max(request.max_results * 4, BASIC_POOL_MIN)]
        texts = [f"{c.title}\n{c.snippet}".strip() for c in pool]
        scores = await self.reranker.score(request.query, texts)
        weight = self.settings.search_rank_weight
        scored = [
            _Scored(c, c.snippet, s, s + search_rank_bonus(c.rank, weight), "snippet")
            for c, s in zip(pool, scores)
        ]
        timings["rank_ms"] = _ms_since(started)
        return scored

    # Advanced mode

    async def _score_pages(
        self,
        candidates: list[Candidate],
        request: SearchRequest,
        stats: SearchStats,
        timings: dict[str, float],
        warnings: list[str],
    ) -> list[_Scored]:
        s = self.settings
        started = time.perf_counter()
        targets = candidates[: request.pages_to_fetch]
        documents = await self._load_documents(targets, request.use_cache, stats, warnings)
        timings["fetch_ms"] = _ms_since(started)

        started = time.perf_counter()
        passages: list[_Scored] = []
        seen: set[str] = set()
        for candidate, doc in zip(targets, documents):
            if doc is not None:
                pieces = chunk_text(doc.text, chunk_size=s.chunk_size, overlap=s.chunk_overlap)
                kind = doc.kind
            else:
                pieces = [candidate.snippet] if candidate.snippet else []
                kind = "snippet"
            for piece in pieces:
                key = dedupe_key(piece)
                if key and key not in seen:
                    seen.add(key)
                    passages.append(_Scored(candidate, piece, 0.0, 0.0, kind, doc))
        stats.chunks_total = len(passages)
        if not passages:
            timings["rank_ms"] = _ms_since(started)
            return []

        keyword_query = " ".join([request.query, *request.extra_queries])
        passages = _prefilter(passages, keyword_query, s.prefilter_top_k)
        keep = drop_near_duplicates([p.text for p in passages])
        passages = [passages[i] for i in keep]

        scores = await self.reranker.score(
            request.query, [f"{p.candidate.title}\n{p.text}" for p in passages]
        )
        for passage, score in zip(passages, scores):
            passage.score = score
            passage.final = score + search_rank_bonus(passage.candidate.rank, s.search_rank_weight)
        stats.chunks_reranked = len(passages)
        timings["rank_ms"] = _ms_since(started)
        return passages

    async def _load_documents(
        self,
        targets: list[Candidate],
        use_cache: bool,
        stats: SearchStats,
        warnings: list[str],
    ) -> list[ExtractedDocument | None]:
        documents: list[ExtractedDocument | None] = [None] * len(targets)

        async def load(index: int, url: str) -> None:
            documents[index] = await self._load_document(url, use_cache, stats)

        tasks = [asyncio.create_task(load(i, c.url)) for i, c in enumerate(targets)]
        deadline = self.settings.fetch_deadline
        if self._browser is not None:
            deadline += self.settings.browser_timeout
        try:
            done, pending = await asyncio.wait(tasks, timeout=deadline)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            warnings.append(f"Skipped {len(pending)} slow page(s) after the {deadline:.1f}s fetch deadline.")
            for task in pending:
                url = targets[tasks.index(task)].url
                self.cache.set(
                    Cache.make_key("page", normalize_url(url)),
                    {"failed": "missed fetch deadline"},
                    self.settings.failed_page_cache_ttl,
                )
        for task in done:
            if task.exception() is not None:
                logger.warning("Loading a page failed unexpectedly: %r", task.exception())
        return documents

    async def _load_document(self, url: str, use_cache: bool, stats: SearchStats) -> ExtractedDocument | None:
        s = self.settings
        key = Cache.make_key("page", normalize_url(url))
        if use_cache:
            cached = self.cache.get(key)
            if cached is not None:
                stats.pages_from_cache += 1
                if "doc" in cached:
                    return ExtractedDocument.from_dict(cached["doc"])
                stats.pages_failed += 1
                return None

        async with self._fetch_slots:
            try:
                page = await self.fetcher.fetch(url)
            except FetchError as exc:
                logger.debug("Fetch failed for %s: %s", url, exc)
                stats.pages_failed += 1
                self.cache.set(key, {"failed": str(exc)}, s.failed_page_cache_ttl)
                return None

        doc = await asyncio.to_thread(self._extract, page)
        if page.kind == "html" and self._browser is not None and (
            doc is None or len(doc.text) < s.min_extracted_chars
        ):
            html = await self._browser.render(url)
            if html:
                rendered = await asyncio.to_thread(extract_html, html, url, s.min_extracted_chars)
                if rendered and len(rendered.text) > len(doc.text if doc else ""):
                    doc = rendered

        if doc is None:
            stats.pages_failed += 1
            self.cache.set(key, {"failed": "no readable text"}, s.failed_page_cache_ttl)
            return None
        stats.pages_fetched += 1
        self.cache.set(key, {"doc": doc.to_dict()}, s.page_cache_ttl)
        return doc

    def _extract(self, page: FetchedPage) -> ExtractedDocument | None:
        if page.kind == "pdf":
            return extract_pdf(page.body, max_pages=self.settings.max_pdf_pages)
        if page.kind == "text":
            return extract_text(page.body)
        return extract_html(page.body, page.final_url, min_chars=self.settings.min_extracted_chars)


def _make_http_client(settings: Settings) -> httpx.AsyncClient:
    headers = {
        "User-Agent": settings.user_agent,
        "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    limits = httpx.Limits(
        max_connections=max(20, settings.max_concurrent_fetches * 2), max_keepalive_connections=20
    )
    http2 = settings.http2
    if http2:
        try:
            import h2  # noqa: F401
        except ImportError:
            http2 = False
    return httpx.AsyncClient(headers=headers, limits=limits, http2=http2, follow_redirects=True)


def _filter_domains(candidates: list[Candidate], request: SearchRequest) -> list[Candidate]:
    kept = [
        c
        for c in candidates
        if (not request.include_domains or domain_matches(c.url, request.include_domains))
        and not (request.exclude_domains and domain_matches(c.url, request.exclude_domains))
    ]
    for rank, candidate in enumerate(kept):
        candidate.rank = rank
    return kept


def _prefilter(passages: list[_Scored], query: str, top_k: int) -> list[_Scored]:
    """Keep the top_k passages by BM25, plus the best passage of every page.

    The per-page guarantee stops a page from vanishing just because it uses
    different words than the query; the cross-encoder then judges it properly.
    """
    bm25 = BM25([f"{p.candidate.title} {p.text}" for p in passages])
    scores = bm25.scores(query)
    order = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)
    chosen = set(order[:top_k])
    best_per_page: dict[str, int] = {}
    for index in order:
        best_per_page.setdefault(passages[index].candidate.url, index)
    chosen.update(best_per_page.values())
    return [passages[i] for i in order if i in chosen]


def _select(
    scored: list[_Scored], request: SearchRequest, warnings: list[str]
) -> tuple[list[Source], str]:
    """Pick the best passages under the source, per-source and size limits; build the context."""
    ranked = sorted(scored, key=lambda p: p.final, reverse=True)
    relevant = [p for p in ranked if p.score >= request.min_score]
    if not relevant and ranked:
        relevant = ranked[: min(LOW_RELEVANCE_FALLBACK, request.max_results)]
        warnings.append(
            f"No result reached min_score={request.min_score}; returning the closest matches, "
            "which may not answer the query."
        )

    per_source = 1 if request.mode == "basic" else request.max_passages_per_source
    budget = request.max_context_chars
    chosen: dict[str, list[_Scored]] = {}
    used = 0
    for item in relevant:
        key = normalize_url(item.candidate.url)
        is_new = key not in chosen
        if is_new and len(chosen) >= request.max_results:
            continue
        if not is_new and len(chosen[key]) >= per_source:
            continue
        cost = len(item.text) + len(PASSAGE_SEPARATOR)
        if is_new:
            cost += len(_header(999, item)) + len(SOURCE_SEPARATOR)
        if used + cost > budget:
            if chosen:
                continue
            room = budget - len(_header(999, item)) - len(SOURCE_SEPARATOR) - len(PASSAGE_SEPARATOR)
            item.text = _truncate(item.text, max(room, 0))
            cost = budget
        chosen.setdefault(key, []).append(item)
        used += cost

    sources: list[Source] = []
    blocks: list[str] = []
    for source_id, items in enumerate(chosen.values(), start=1):
        first = items[0]
        c = first.candidate
        passages = [Passage(text=p.text, score=round(p.score, 4)) for p in items if p.text]
        doc = next((p.doc for p in items if p.doc is not None), None)
        sources.append(
            Source(
                id=source_id,
                title=c.title,
                url=c.url,
                domain=domain_of(c.url),
                snippet=c.snippet,
                published_date=_published_date(c, doc),
                engines=c.engines,
                content_kind=first.kind,
                score=round(max(p.score for p in items), 4),
                passages=passages if request.mode == "advanced" else [],
            )
        )
        body = PASSAGE_SEPARATOR.join(p.text for p in items if p.text)
        blocks.append(_header(source_id, first) + (PASSAGE_SEPARATOR + body if body else ""))
    return sources, SOURCE_SEPARATOR.join(blocks)


def _header(source_id: int, item: _Scored) -> str:
    c = item.candidate
    lines = [f"[{source_id}] {c.title}", f"URL: {c.url}"]
    date = _published_date(c, item.doc)
    if date:
        lines.append(f"Published: {date}")
    return "\n".join(lines)


def _published_date(candidate: Candidate, doc: ExtractedDocument | None) -> str | None:
    """Search engine dates are preferred; page dates can be guesses from copyright footers."""
    date = candidate.published_date or (doc.published_date if doc else None)
    if not date:
        return None
    match = _ISO_DATE.match(date)
    return match.group(0) if match else date


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    cut = text[: limit - 3].rsplit(" ", 1)[0]
    return cut + "..."


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
