# agentic-web-search

A POC of how agent web search tools (like Tavily) work, built only on free pieces:
SearXNG for search, trafilatura and pypdf for reading pages, and a local cross-encoder for ranking.

- `web_search.py`: the original v1 script.
- `v2/`: the improved version with two modes.

## Modes (v2)

| Mode | What it does | Typical time |
| --- | --- | --- |
| `basic` | Searches and reranks the search snippets. No page downloads. | about 1 s |
| `advanced` | Also downloads the top pages (HTML and PDF), splits them into chunks, keeps the best passages. | 4 to 7 s |

## Setup

1. Start SearXNG (needs Docker):

   ```powershell
   cd searxng-local\searxng
   docker compose up -d
   ```

2. Install v2:

   ```powershell
   cd v2
   python -m venv .venv
   .venv\Scripts\pip install -e ".[server,mcp]"
   ```

   The reranker model (about 90 MB) downloads on the first search.

## Usage

Command line:

```powershell
.venv\Scripts\python -m agentic_search search "What is BM25?"
.venv\Scripts\python -m agentic_search search "What is BM25?" --mode advanced
.venv\Scripts\python -m agentic_search search "What is BM25?" --format json --output result.json
```

`--format` can be `text` (readable), `json` (full result) or `context` (only the text to give an LLM).
Run `python -m agentic_search search --help` for all options, such as `--include-domain`, `--time-range` and `--extra-query`.

Python:

```python
import asyncio
from agentic_search import SearchEngine

async def main():
    async with SearchEngine() as engine:
        result = await engine.search("What is BM25?", mode="advanced")
        print(result.context)

asyncio.run(main())
```

HTTP server: `python -m agentic_search serve`, then `POST http://127.0.0.1:8000/search` with
`{"query": "What is BM25?", "mode": "advanced"}`. Interactive docs are at `/docs`.

MCP server for Cursor or Claude: `python -m agentic_search mcp` (stdio), exposing a `web_search` tool.

## Output

- `context`: ready-to-use text for an LLM, with `[1]`, `[2]` citation numbers.
- `sources`: title, URL, date, score and (in advanced mode) the chosen passages for each source.
- `stats`, `timings_ms`, `warnings`: what happened and how long each step took.

## What changed from v1

- Returns only the best passages under a size limit (about 8,000 characters instead of 500,000).
- At most 3 passages per source, with duplicates removed.
- A BM25 keyword filter runs first, so the slow cross-encoder only scores about 40 chunks.
- Page downloads share one deadline (4 s by default), so a slow site can't stall the search.
- Searches and pages are cached in SQLite (`.cache/`), so repeated searches are much faster.
- Chunks split on sentence boundaries, and PDFs are read.
- Advanced mode also searches a keyword-only version of the question and merges the results.

Settings can be changed with environment variables, for example
`AGENTIC_SEARCH_SEARXNG_URL` or `AGENTIC_SEARCH_FETCH_DEADLINE` (see `v2/agentic_search/config.py`).

## Tests

```powershell
cd v2
.venv\Scripts\python -m pytest
```

## LinkedIn post

Image to attach: `assets/linkedin-architecture.png`

![Agentic Web Search architecture](assets/linkedin-architecture.png)

```text
I have always been curious about how web search tools for AI agents, like Tavily, actually work. So I dug deep into it and built a free solution. 🔍

When an agent answers a question about something recent, it doesn't "know" the answer. It searches, reads a few pages, and puts the most relevant parts into its prompt. Here is how I built that pipeline, step by step:

1. Search with SearXNG
A free, self-hosted metasearch engine running in Docker. It sends one query to DuckDuckGo, Brave, Bing, Wikipedia and more, and returns one merged JSON list. No API key, no quota, no bill.

2. Search more than one way
The question is also searched as plain keywords ("How does X improve Y?" becomes "X improve Y"). Both searches run in parallel, and Reciprocal Rank Fusion merges the results, so pages found by both rank highest.

3. Two modes
• Basic: rerank only the search snippets. About 0.5 seconds.
• Advanced: download the top 10 pages and read them. About 2.6 seconds.

4. Download with a deadline
All pages download in parallel and share one 4-second deadline. A slow website can't hold up the whole search anymore.

5. Extract clean text
trafilatura removes menus, ads and footers from HTML, and pypdf reads PDFs (often the best sources for technical questions).

6. Chunk by sentences
Pages are split into chunks of up to 800 characters along sentence boundaries, with a small overlap, so no fact gets cut in half.

7. Filter cheaply first
BM25 keyword scoring cuts 145 chunks down to the best 40 in milliseconds, and duplicate passages are removed.

8. Rerank with a cross-encoder
A small local model (MiniLM, 22M parameters, runs on a CPU) reads the question and each passage together and scores how well the passage answers it.

9. Keep only the best
At most 5 sources, 3 passages each, within an 8,000-character budget, with [1], [2] citations ready for the LLM.

10. Cache everything
Searches and pages are cached in SQLite, so a repeated search took 0.73 seconds instead of 2.6.

The biggest lesson: the hard part isn't finding pages, it's throwing away almost everything. My first version sent 513,000 characters to the LLM. The new one sends about 7,800 from the same search.

It runs from the command line, from Python, as an HTTP API, or as an MCP tool for Cursor and Claude.

The numbers (same query, laptop CPU, no GPU):
• Context sent to the LLM: 513,371 → 7,813 characters (65x smaller)
• Chunks scored by the model: 602 → 42 (14x fewer)
• Basic mode: 0.47 s
• Advanced mode: 2.64 s
• Repeated search (cached): 0.73 s (3.6x faster)
• Sources per answer: 5, each with citations
• Cost: $0, no API keys

Code: https://github.com/HGSChandeepa/agentic-web-search

#AI #AIAgents #RAG #WebSearch #OpenSource #Python #LLM
```
