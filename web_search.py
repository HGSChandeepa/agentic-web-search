import asyncio
from dataclasses import asdict, dataclass
import json
import re
from pathlib import Path

import httpx
from sentence_transformers import CrossEncoder
import trafilatura


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str = ""


@dataclass
class RankedChunk:
    chunk_id: int
    title: str
    url: str
    text: str
    score: float


@dataclass
class RetrievedDocument:
    title: str
    url: str
    snippet: str
    text: str


class SearXNGSearchProvider:
    def __init__(self, base_url: str = "http://localhost:8080", timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def search(self, query: str) -> list[SearchResult]:
        params = {"q": query, "format": "json"}
        headers = {"User-Agent": "Mozilla/5.0 (compatible; LocalAgentSearch/1.0)"}
        async with httpx.AsyncClient(timeout=self.timeout, headers=headers) as client:
            resp = await client.get(f"{self.base_url}/search", params=params)
            resp.raise_for_status()
            data = resp.json()

        results: list[SearchResult] = []
        seen_urls: set[str] = set()
        for item in data.get("results", []):
            url = item.get("url")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            results.append(
                SearchResult(
                    title=item.get("title", "Untitled"),
                    url=url,
                    snippet=item.get("content", ""),
                )
            )
        return results


async def fetch_and_extract(
    client: httpx.AsyncClient,
    result: SearchResult,
) -> tuple[SearchResult, str]:
    try:
        resp = await client.get(result.url, follow_redirects=True)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "")
        if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
            return result, ""
    except httpx.HTTPError:
        return result, ""

    extracted = await asyncio.to_thread(
        trafilatura.extract,
        resp.text,
        url=result.url,
        include_comments=False,
        include_tables=True,
        favor_precision=True,
    )
    if not extracted:
        return result, ""
    return result, extracted


def chunk_text(
    text: str,
    chunk_size: int = 700,
    overlap: int = 120,
) -> list[str]:
    normalized = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not normalized:
        return []

    paragraphs = [p.strip() for p in normalized.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(para) > chunk_size:
                step = max(1, chunk_size - overlap)
                for start in range(0, len(para), step):
                    piece = para[start : start + chunk_size].strip()
                    if piece:
                        chunks.append(piece)
                current = ""
            else:
                current = para

    if current:
        chunks.append(current)

    return chunks


class AgentSearchPipeline:
    def __init__(
        self,
        search_provider: SearXNGSearchProvider,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        fetch_timeout: float = 8.0,
    ) -> None:
        self.search_provider = search_provider
        self.reranker = CrossEncoder(reranker_model)
        self.fetch_timeout = fetch_timeout

    async def retrieve_context(
        self,
        query: str,
    ) -> tuple[list[RankedChunk], str, list[RetrievedDocument]]:
        candidates = await self.search_provider.search(query)
        if not candidates:
            return [], "", []

        headers = {"User-Agent": "Mozilla/5.0 (compatible; AgentSearchBot/0.1)"}
        async with httpx.AsyncClient(timeout=self.fetch_timeout, headers=headers) as client:
            extracted_pairs = await asyncio.gather(
                *(fetch_and_extract(client, item) for item in candidates)
            )

        documents = [
            RetrievedDocument(
                title=meta.title,
                url=meta.url,
                snippet=meta.snippet,
                text=body or meta.snippet,
            )
            for meta, body in extracted_pairs
        ]

        passages: list[tuple[SearchResult, str]] = []
        for meta, body in extracted_pairs:
            if body:
                for chunk in chunk_text(body):
                    passages.append((meta, chunk))
            elif meta.snippet:
                passages.append((meta, meta.snippet))

        if not passages:
            return [], "", documents

        pairs = [[query, chunk] for _, chunk in passages]
        raw_scores = await asyncio.to_thread(self.reranker.predict, pairs)

        scored = sorted(
            zip(passages, [float(s) for s in raw_scores]),
            key=lambda item: item[1],
            reverse=True,
        )

        ranked_chunks = [
            RankedChunk(
                chunk_id=idx,
                title=meta.title,
                url=meta.url,
                text=chunk,
                score=score,
            )
            for idx, ((meta, chunk), score) in enumerate(scored, start=1)
        ]

        formatted_blocks = [
            f"[{c.chunk_id}] {c.title}\nSource: {c.url}\nScore: {c.score:.2f}\n{c.text}"
            for c in ranked_chunks
        ]
        return ranked_chunks, "\n\n---\n\n".join(formatted_blocks), documents


async def main() -> None:
    provider = SearXNGSearchProvider(base_url="http://localhost:8080")
    pipeline = AgentSearchPipeline(search_provider=provider)
    query = "How does cross-encoder reranking improve RAG retrieval accuracy?"
    chunks, context, documents = await pipeline.retrieve_context(query=query)

    output_path = Path(__file__).with_name("search_result.json")
    output_path.write_text(
        json.dumps(
            {
                "query": query,
                "documents": [asdict(document) for document in documents],
                "chunks": [asdict(chunk) for chunk in chunks],
                "context": context,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"Selected {len(chunks)} chunks:\n")
    print(context)
    print("\nFull extracted documents:")
    for document in documents:
        print(f"\nTitle: {document.title}\nSource: {document.url}\n{document.text}")
    print(f"\nSaved full result to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())