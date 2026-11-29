"""Client for a self-hosted SearXNG instance (free, no API key)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import httpx

from ..urls import is_http_url

logger = logging.getLogger(__name__)


class SearchProviderError(RuntimeError):
    """SearXNG could not be reached or returned something unusable."""


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str = ""
    engines: list[str] = field(default_factory=list)
    published_date: str | None = None


@dataclass
class SearchPage:
    hits: list[SearchHit]
    unresponsive_engines: list[str] = field(default_factory=list)


class SearXNGClient:
    def __init__(self, base_url: str, client: httpx.AsyncClient, timeout: float = 8.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = client
        self.timeout = timeout

    async def search(
        self,
        query: str,
        *,
        time_range: str | None = None,
        language: str | None = None,
        categories: list[str] | None = None,
        engines: list[str] | None = None,
    ) -> SearchPage:
        params: dict[str, str] = {"q": query, "format": "json"}
        if time_range:
            params["time_range"] = time_range
        if language:
            params["language"] = language
        if categories:
            params["categories"] = ",".join(categories)
        if engines:
            params["engines"] = ",".join(engines)

        url = f"{self.base_url}/search"
        try:
            resp = await self.client.get(url, params=params, timeout=self.timeout)
        except httpx.ConnectError as exc:
            raise SearchProviderError(
                f"Could not connect to SearXNG at {self.base_url}. Is the container running? "
                "Start it with 'docker compose up -d' in the searxng folder."
            ) from exc
        except httpx.TimeoutException as exc:
            raise SearchProviderError(f"SearXNG did not answer within {self.timeout:.0f}s.") from exc
        except httpx.HTTPError as exc:
            raise SearchProviderError(f"Request to SearXNG failed: {exc}") from exc

        if resp.status_code == 403:
            raise SearchProviderError(
                "SearXNG refused the JSON request (HTTP 403). Add 'json' to search.formats in settings.yml."
            )
        if resp.status_code == 429:
            raise SearchProviderError(
                "SearXNG rate-limited the request (HTTP 429). Set server.limiter to false in settings.yml."
            )
        if resp.status_code >= 400:
            raise SearchProviderError(f"SearXNG returned HTTP {resp.status_code}.")

        try:
            data = resp.json()
        except ValueError as exc:
            raise SearchProviderError("SearXNG returned a response that is not JSON.") from exc

        hits: list[SearchHit] = []
        seen: set[str] = set()
        for item in data.get("results", []):
            url = (item.get("url") or "").strip()
            if not is_http_url(url) or url in seen:
                continue
            seen.add(url)
            hits.append(
                SearchHit(
                    title=(item.get("title") or "").strip() or url,
                    url=url,
                    snippet=(item.get("content") or "").strip(),
                    engines=list(item.get("engines") or ([item["engine"]] if item.get("engine") else [])),
                    published_date=item.get("publishedDate") or None,
                )
            )

        unresponsive = [
            str(entry[0]) if isinstance(entry, (list, tuple)) and entry else str(entry)
            for entry in data.get("unresponsive_engines", [])
        ]
        logger.debug("SearXNG returned %d results for %r", len(hits), query)
        return SearchPage(hits=hits, unresponsive_engines=unresponsive)
