"""Turn downloaded HTML, PDF or plain text into clean article text plus metadata."""

from __future__ import annotations

import io
import json
import logging
import re
from dataclasses import asdict, dataclass

import trafilatura

logger = logging.getLogger(__name__)
logging.getLogger("pypdf").setLevel(logging.ERROR)
logging.getLogger("trafilatura").setLevel(logging.ERROR)


@dataclass
class ExtractedDocument:
    text: str
    kind: str
    title: str | None = None
    published_date: str | None = None
    author: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ExtractedDocument:
        return cls(**data)


def extract_html(body: bytes | str, url: str, min_chars: int = 300) -> ExtractedDocument | None:
    """Main article text from an HTML page, or None when there is nothing useful.

    Precision mode is tried first because it drops navigation and boilerplate.
    If that keeps too little text, recall mode gets a second chance.
    """
    result = _trafilatura_json(body, url, favor_precision=True)
    if result is None or len(result.get("text") or "") < min_chars:
        recall = _trafilatura_json(body, url, favor_recall=True)
        if recall and len(recall.get("text") or "") > len((result or {}).get("text") or ""):
            result = recall
    if not result or not (result.get("text") or "").strip():
        return None
    return ExtractedDocument(
        text=result["text"].strip(),
        kind="html",
        title=result.get("title") or None,
        published_date=result.get("date") or None,
        author=result.get("author") or None,
    )


def _trafilatura_json(body: bytes | str, url: str, **options: bool) -> dict | None:
    try:
        raw = trafilatura.extract(
            body,
            url=url,
            output_format="json",
            with_metadata=True,
            include_comments=False,
            include_tables=True,
            **options,
        )
    except Exception as exc:  # trafilatura can fail on very broken markup
        logger.debug("trafilatura failed for %s: %s", url, exc)
        return None
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


def extract_pdf(body: bytes, max_pages: int = 30) -> ExtractedDocument | None:
    """Text of the first ``max_pages`` pages of a PDF, with lines re-joined into paragraphs."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(body))
        pages = []
        for page in reader.pages[:max_pages]:
            pages.append(page.extract_text() or "")
        title = None
        if reader.metadata and reader.metadata.title:
            title = str(reader.metadata.title).strip() or None
    except Exception as exc:  # pypdf raises many exception types on damaged files
        logger.debug("PDF extraction failed: %s", exc)
        return None

    text = _reflow_pdf_text("\n\n".join(pages))
    if not text:
        return None
    return ExtractedDocument(text=text, kind="pdf", title=title)


def _reflow_pdf_text(text: str) -> str:
    """PDF text has a hard line break at the end of every printed line; undo that."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    paragraphs = re.split(r"\n\s*\n", text)
    cleaned = [" ".join(p.split()) for p in paragraphs]
    return "\n".join(p for p in cleaned if p)


def extract_text(body: bytes) -> ExtractedDocument | None:
    text = body.decode("utf-8", errors="replace").strip()
    return ExtractedDocument(text=text, kind="text") if text else None
