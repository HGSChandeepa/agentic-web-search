"""MCP server so agents (Cursor, Claude Desktop, ...) can call the search as a tool.

Runs on stdio: ``python -m agentic_search mcp``. Stdout carries the MCP protocol,
so this module must never print; logs go to stderr.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Literal

from mcp.server.mcpserver import MCPServer

from .config import Settings
from .models import SearchRequest, SearchResponse
from .pipeline import SearchEngine
from .providers import SearchProviderError

logger = logging.getLogger(__name__)

INSTRUCTIONS = (
    "web_search finds current information on the web. Use mode='basic' (about 1 second) for "
    "quick facts and to discover sources; use mode='advanced' (a few seconds) when you need "
    "details, numbers or explanations from the pages themselves. Cite sources with their [n] numbers."
)


def build_server(settings: Settings | None = None, engine: SearchEngine | None = None) -> MCPServer:
    state: dict[str, SearchEngine] = {"engine": engine} if engine is not None else {}

    @asynccontextmanager
    async def lifespan(server: MCPServer):
        engine = state.get("engine") or SearchEngine(settings or Settings.from_env())
        await engine.start()
        state["engine"] = engine
        warmup = asyncio.create_task(engine.warmup())
        try:
            yield {}
        finally:
            warmup.cancel()
            await engine.close()

    server = MCPServer("agentic-web-search", instructions=INSTRUCTIONS, lifespan=lifespan)

    @server.tool()
    async def web_search(
        query: str,
        mode: Literal["basic", "advanced"] = "basic",
        max_results: int = 5,
        extra_queries: list[str] | None = None,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        time_range: Literal["day", "week", "month", "year"] | None = None,
    ) -> str:
        """Search the web and return relevant, cited text.

        Args:
            query: The question or search terms. A full natural-language question works well.
            mode: 'basic' ranks search snippets only (fast). 'advanced' reads the pages and returns
                the most relevant passages (slower, much more detail).
            max_results: Maximum number of sources to return (1-20).
            extra_queries: Up to 4 alternative phrasings to search at the same time, which
                finds more good sources. For example synonyms or a more technical wording.
            include_domains: Only return results from these domains, for example ['python.org'].
            exclude_domains: Never return results from these domains.
            time_range: Only results from the last 'day', 'week', 'month' or 'year'.
        """
        request = SearchRequest(
            query=query,
            mode=mode,
            max_results=max_results,
            extra_queries=extra_queries or [],
            include_domains=include_domains or [],
            exclude_domains=exclude_domains or [],
            time_range=time_range,
        )
        engine = state.get("engine")
        if engine is None:
            engine = SearchEngine(settings or Settings.from_env())
            state["engine"] = engine
        try:
            response = await engine.search(request)
        except SearchProviderError as exc:
            return f"Search failed: {exc}"
        return format_for_agent(response)

    return server


def format_for_agent(response: SearchResponse) -> str:
    if not response.sources:
        notes = " ".join(response.warnings) or "No results."
        return f"No results found for '{response.query}'. {notes}"
    parts = [response.context]
    if response.warnings:
        parts.append("Notes: " + " ".join(response.warnings))
    return "\n\n".join(parts)


def run_mcp(settings: Settings) -> None:
    build_server(settings).run("stdio")
