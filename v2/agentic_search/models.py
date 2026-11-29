"""Request and response models shared by the CLI, Python API, HTTP server and MCP server."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Mode = Literal["basic", "advanced"]
TimeRange = Literal["day", "week", "month", "year"]
ContentKind = Literal["html", "pdf", "text", "snippet"]


class SearchRequest(BaseModel):
    """Everything a caller can ask for. Only ``query`` is required."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=400, description="The question or search terms.")
    mode: Mode = Field(
        "basic",
        description="'basic' ranks search snippets only (fast). "
        "'advanced' downloads pages and ranks passages from their full text.",
    )
    max_results: int = Field(5, ge=1, le=20, description="Maximum number of sources to return.")
    max_passages_per_source: int = Field(
        3, ge=1, le=10, description="Advanced mode: maximum passages kept from one source."
    )
    max_context_chars: int = Field(
        8000, ge=500, le=100_000, description="Size budget for the ready-to-use 'context' string."
    )
    pages_to_fetch: int = Field(
        10, ge=1, le=30, description="Advanced mode: how many top search results to download."
    )
    extra_queries: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="Alternative phrasings searched in parallel and merged with the main query.",
    )
    auto_expand_query: bool = Field(
        True, description="Advanced mode: also search a keyword-only version of the query."
    )
    include_domains: list[str] = Field(
        default_factory=list, max_length=10, description="Only return results from these domains."
    )
    exclude_domains: list[str] = Field(
        default_factory=list, max_length=50, description="Never return results from these domains."
    )
    time_range: TimeRange | None = Field(None, description="Only results from the last day/week/month/year.")
    language: str | None = Field(None, description="Search language, for example 'en' or 'de-DE'.")
    categories: list[str] = Field(
        default_factory=list, description="SearXNG categories, for example ['general'], ['news'], ['science']."
    )
    engines: list[str] = Field(
        default_factory=list, description="Restrict to specific SearXNG engines, for example ['duckduckgo', 'brave']."
    )
    min_score: float = Field(
        0.0,
        description="Relevance threshold for the reranker. Scores above 0 usually mean relevant; "
        "lower it to get more (noisier) results.",
    )
    use_cache: bool = Field(True, description="Reuse cached search results and pages.")

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("query must not be blank")
        return value

    @field_validator("extra_queries")
    @classmethod
    def _clean_queries(cls, values: list[str]) -> list[str]:
        cleaned = [" ".join(v.split()) for v in values]
        return [v[:400] for v in cleaned if v]

    @field_validator("include_domains", "exclude_domains")
    @classmethod
    def _clean_domains(cls, values: list[str]) -> list[str]:
        return [d for d in (normalize_domain(v) for v in values) if d]

    @field_validator("language")
    @classmethod
    def _clean_language(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


def normalize_domain(value: str) -> str:
    """Turn 'https://www.Example.com/path' or 'example.com' into 'example.com'."""
    value = value.strip().lower()
    if "://" in value:
        value = value.split("://", 1)[1]
    value = value.split("/", 1)[0].split(":", 1)[0]
    if value.startswith("www."):
        value = value[4:]
    return value.strip(".")


class Passage(BaseModel):
    text: str
    score: float


class Source(BaseModel):
    id: int = Field(description="Citation number used in 'context', starting at 1.")
    title: str
    url: str
    domain: str
    snippet: str = Field(description="The search engine snippet.")
    published_date: str | None = None
    engines: list[str] = Field(default_factory=list, description="SearXNG engines that returned this URL.")
    content_kind: ContentKind = Field(
        description="'html', 'pdf' or 'text' when the page was read, 'snippet' when only the snippet was used."
    )
    score: float = Field(description="Best reranker score for this source (higher is more relevant).")
    passages: list[Passage] = Field(
        default_factory=list, description="Advanced mode: the best passages from the page, best first."
    )


class SearchStats(BaseModel):
    search_results: int = 0
    pages_fetched: int = 0
    pages_failed: int = 0
    pages_from_cache: int = 0
    chunks_total: int = 0
    chunks_reranked: int = 0


class SearchResponse(BaseModel):
    query: str
    mode: Mode
    queries_used: list[str]
    context: str = Field(description="Ready-to-paste text for an LLM prompt, with [n] citation markers.")
    sources: list[Source]
    stats: SearchStats
    timings_ms: dict[str, float]
    warnings: list[str] = Field(default_factory=list)
