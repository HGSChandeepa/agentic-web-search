"""Runtime settings for the search engine.

Every field can be overridden with an environment variable named
``AGENTIC_SEARCH_<FIELD_NAME_IN_UPPER_CASE>``, for example
``AGENTIC_SEARCH_SEARXNG_URL=http://localhost:8888``.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from typing import Any

ENV_PREFIX = "AGENTIC_SEARCH_"

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class Settings:
    # SearXNG
    searxng_url: str = "http://localhost:8080"
    search_timeout: float = 8.0

    # Page fetching (advanced mode)
    fetch_timeout: float = 5.0
    fetch_deadline: float = 4.0
    max_concurrent_fetches: int = 10
    max_html_bytes: int = 3_000_000
    max_pdf_bytes: int = 15_000_000
    max_pdf_pages: int = 30
    user_agent: str = DEFAULT_USER_AGENT
    http2: bool = True

    # Optional headless browser for pages that need JavaScript
    browser_fallback: bool = False
    browser_timeout: float = 8.0
    min_extracted_chars: int = 300

    # Chunking and ranking
    chunk_size: int = 800
    chunk_overlap: int = 150
    prefilter_top_k: int = 40
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    reranker_backend: str = "torch"
    reranker_device: str | None = None
    rerank_batch_size: int = 32
    search_rank_weight: float = 1.0

    # Cache
    cache_enabled: bool = True
    cache_path: str = ".cache/agentic_search.sqlite3"
    search_cache_ttl: int = 3600
    page_cache_ttl: int = 86_400
    failed_page_cache_ttl: int = 600

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.reranker_backend not in {"torch", "onnx", "openvino"}:
            raise ValueError("reranker_backend must be 'torch', 'onnx' or 'openvino'")
        for name in ("search_timeout", "fetch_timeout", "fetch_deadline", "browser_timeout"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("max_concurrent_fetches", "prefilter_top_k", "rerank_batch_size", "chunk_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")

    @classmethod
    def from_env(cls, **overrides: Any) -> Settings:
        """Build settings from defaults, then environment variables, then ``overrides``."""
        values: dict[str, Any] = {}
        for field in dataclasses.fields(cls):
            raw = os.environ.get(ENV_PREFIX + field.name.upper())
            if raw is not None:
                values[field.name] = _parse_value(field.name, raw, field.default)
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)


def _parse_value(name: str, raw: str, default: Any) -> Any:
    raw = raw.strip()
    try:
        if isinstance(default, bool):
            lowered = raw.lower()
            if lowered in _TRUE_VALUES:
                return True
            if lowered in _FALSE_VALUES:
                return False
            raise ValueError(raw)
        if isinstance(default, int):
            return int(raw)
        if isinstance(default, float):
            return float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid value for {ENV_PREFIX}{name.upper()}: {raw!r}") from exc
    if default is None and raw == "":
        return None
    return raw
