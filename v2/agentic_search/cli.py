"""Command line interface: ``python -m agentic_search {search,serve,mcp} ...``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from pydantic import ValidationError

from .config import Settings
from .models import SearchRequest, SearchResponse
from .providers import SearchProviderError

EXIT_INVALID_INPUT = 2
EXIT_SEARCH_FAILED = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agentic_search",
        description="Free, self-hosted web search for AI agents (SearXNG + local reranking).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("search", help="Run one search and print the result.")
    s.add_argument("query", help="The question or search terms (quote it).")
    s.add_argument("--mode", choices=["basic", "advanced"], default="basic",
                   help="basic: rank snippets only, about 1s. advanced: read pages, a few seconds.")
    s.add_argument("--max-results", type=int, default=5, help="Maximum number of sources (1-20).")
    s.add_argument("--max-passages-per-source", type=int, default=3,
                   help="Advanced mode: passages kept per source (1-10).")
    s.add_argument("--max-context-chars", type=int, default=8000, help="Size budget for the context text.")
    s.add_argument("--pages-to-fetch", type=int, default=10, help="Advanced mode: pages to download (1-30).")
    s.add_argument("--extra-query", action="append", default=[], metavar="QUERY",
                   help="Another phrasing to search as well. Repeatable, up to 4.")
    s.add_argument("--no-auto-expand", action="store_true",
                   help="Advanced mode: do not add the automatic keyword-only query.")
    s.add_argument("--include-domain", action="append", default=[], metavar="DOMAIN",
                   help="Only use results from this domain. Repeatable.")
    s.add_argument("--exclude-domain", action="append", default=[], metavar="DOMAIN",
                   help="Never use results from this domain. Repeatable.")
    s.add_argument("--time-range", choices=["day", "week", "month", "year"])
    s.add_argument("--language", help="Search language, for example en or de-DE.")
    s.add_argument("--category", action="append", default=[], metavar="NAME",
                   help="SearXNG category such as general, news, science, it. Repeatable.")
    s.add_argument("--engine", action="append", default=[], metavar="NAME",
                   help="Only use this SearXNG engine, for example duckduckgo. Repeatable.")
    s.add_argument("--min-score", type=float, default=0.0, help="Reranker relevance threshold (default 0).")
    s.add_argument("--no-cache", action="store_true", help="Ignore cached searches and pages.")
    s.add_argument("--format", choices=["text", "json", "context"], default="text",
                   help="text: readable summary. json: full response. context: only the LLM context.")
    s.add_argument("--output", type=Path, help="Also save the full JSON response to this file.")
    _add_common(s)

    srv = sub.add_parser("serve", help="Start the HTTP API (POST /search).")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    _add_common(srv)

    m = sub.add_parser("mcp", help="Start the MCP server on stdio (for Cursor, Claude Desktop, ...).")
    _add_common(m)
    return parser


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--searxng-url", help="SearXNG base URL (default http://localhost:8080).")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="-v for info logs, -vv for debug.")


def main(argv: list[str] | None = None) -> int:
    _prepare_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    try:
        settings = Settings.from_env(searxng_url=args.searxng_url)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT

    if args.command == "serve":
        from .server import run_server

        run_server(settings, host=args.host, port=args.port)
        return 0
    if args.command == "mcp":
        from .mcp_server import run_mcp

        run_mcp(settings)
        return 0
    return _run_search(args, settings)


def _run_search(args: argparse.Namespace, settings: Settings) -> int:
    try:
        request = SearchRequest(
            query=args.query,
            mode=args.mode,
            max_results=args.max_results,
            max_passages_per_source=args.max_passages_per_source,
            max_context_chars=args.max_context_chars,
            pages_to_fetch=args.pages_to_fetch,
            extra_queries=args.extra_query,
            auto_expand_query=not args.no_auto_expand,
            include_domains=args.include_domain,
            exclude_domains=args.exclude_domain,
            time_range=args.time_range,
            language=args.language,
            categories=args.category,
            engines=args.engine,
            min_score=args.min_score,
            use_cache=not args.no_cache,
        )
    except ValidationError as exc:
        print("Invalid input:", file=sys.stderr)
        for error in exc.errors():
            field = ".".join(str(part) for part in error["loc"]) or "request"
            print(f"  {field}: {error['msg']}", file=sys.stderr)
        return EXIT_INVALID_INPUT

    try:
        response = asyncio.run(_search(request, settings))
    except SearchProviderError as exc:
        print(f"Search failed: {exc}", file=sys.stderr)
        return EXIT_SEARCH_FAILED

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(response.model_dump_json(indent=2), encoding="utf-8")

    if args.format == "json":
        print(response.model_dump_json(indent=2))
    elif args.format == "context":
        print(response.context)
    else:
        print(format_text(response))
    if args.output:
        print(f"\nSaved full JSON to {args.output}", file=sys.stderr)
    return 0


async def _search(request: SearchRequest, settings: Settings) -> SearchResponse:
    from .pipeline import SearchEngine

    async with SearchEngine(settings) as engine:
        return await engine.search(request)


def format_text(response: SearchResponse) -> str:
    lines = [f"Query: {response.query}  (mode: {response.mode})", ""]
    if response.context:
        lines += ["=== Context ===", response.context, ""]
    lines.append("=== Sources ===")
    for source in response.sources:
        date = f", {source.published_date}" if source.published_date else ""
        lines.append(f"[{source.id}] {source.title} ({source.domain}{date}) score={source.score:.2f}")
        lines.append(f"    {source.url}")
    if not response.sources:
        lines.append("(none)")
    st = response.stats
    timing = ", ".join(f"{k.removesuffix('_ms')}={v:.0f}ms" for k, v in response.timings_ms.items())
    lines += [
        "",
        f"Stats: {st.search_results} search results, {st.pages_fetched} pages read "
        f"({st.pages_from_cache} from cache), {st.pages_failed} failed, "
        f"{st.chunks_reranked}/{st.chunks_total} chunks reranked",
        f"Timings: {timing}",
    ]
    for warning in response.warnings:
        lines.append(f"Warning: {warning}")
    return "\n".join(lines)


def _prepare_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def _configure_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity == 0 else logging.INFO if verbosity == 1 else logging.DEBUG
    logging.basicConfig(level=level, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s")
    if verbosity < 2:
        for noisy in ("httpx", "httpcore", "hpack", "sentence_transformers", "transformers", "urllib3"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


if __name__ == "__main__":
    sys.exit(main())
