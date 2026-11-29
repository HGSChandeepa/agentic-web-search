"""Download pages with a size cap and simple content-type detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import httpx

logger = logging.getLogger(__name__)

PageKind = Literal["html", "pdf"]

_HTML_TYPES = ("text/html", "application/xhtml+xml")
_TEXT_TYPES = ("text/plain", "text/markdown")


class FetchError(Exception):
    """A page could not be used. The message is short and safe to show to users."""


@dataclass
class FetchedPage:
    url: str
    final_url: str
    kind: PageKind | Literal["text"]
    body: bytes
    truncated: bool = False


class PageFetcher:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        timeout: float = 5.0,
        max_html_bytes: int = 3_000_000,
        max_pdf_bytes: int = 15_000_000,
    ) -> None:
        self.client = client
        self.timeout = timeout
        self.max_html_bytes = max_html_bytes
        self.max_pdf_bytes = max_pdf_bytes

    async def fetch(self, url: str) -> FetchedPage:
        try:
            async with self.client.stream("GET", url, timeout=self.timeout, follow_redirects=True) as resp:
                if resp.status_code >= 400:
                    raise FetchError(f"HTTP {resp.status_code}")
                content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                kind = _guess_kind(content_type, str(resp.url))
                if kind is None:
                    raise FetchError(f"unsupported content type '{content_type or 'unknown'}'")

                limit = self.max_pdf_bytes if kind == "pdf" else self.max_html_bytes
                declared = resp.headers.get("content-length")
                if kind == "pdf" and declared and declared.isdigit() and int(declared) > limit:
                    raise FetchError("PDF too large")

                body = bytearray()
                truncated = False
                async for chunk in resp.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > limit:
                        truncated = True
                        break
                final_url = str(resp.url)
        except httpx.TimeoutException as exc:
            raise FetchError("timed out") from exc
        except httpx.HTTPError as exc:
            raise FetchError(type(exc).__name__) from exc

        data = bytes(body)
        if kind != "pdf" and data[:5] == b"%PDF-":
            kind = "pdf"
        if kind == "pdf" and truncated:
            raise FetchError("PDF too large")
        if truncated:
            data = data[: self.max_html_bytes]
        return FetchedPage(url=url, final_url=final_url, kind=kind, body=data, truncated=truncated)


def _guess_kind(content_type: str, url: str) -> PageKind | Literal["text"] | None:
    if content_type == "application/pdf" or (
        content_type in {"", "application/octet-stream", "binary/octet-stream"}
        and url.lower().split("?", 1)[0].endswith(".pdf")
    ):
        return "pdf"
    if content_type in _HTML_TYPES or content_type == "":
        return "html"
    if content_type in _TEXT_TYPES:
        return "text"
    return None
