"""HTTP API. Start with ``python -m agentic_search serve`` and open http://127.0.0.1:8000/docs."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import ValidationError

from . import __version__
from .config import Settings
from .models import Mode, SearchRequest, SearchResponse
from .pipeline import SearchEngine
from .providers import SearchProviderError

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, engine: SearchEngine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        search_engine = engine or SearchEngine(settings or Settings.from_env())
        await search_engine.start()
        app.state.engine = search_engine
        warmup = asyncio.create_task(search_engine.warmup())
        warmup.add_done_callback(_log_warmup_failure)
        try:
            yield
        finally:
            warmup.cancel()
            await search_engine.close()

    app = FastAPI(
        title="Agentic Web Search",
        version=__version__,
        description="Free, self-hosted web search for AI agents. "
        "Use mode='basic' for fast snippet answers and mode='advanced' for full-page passages.",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health(request: Request) -> dict:
        reranker = request.app.state.engine.reranker
        return {"status": "ok", "reranker_loaded": bool(getattr(reranker, "loaded", True))}

    @app.post("/search", response_model=SearchResponse)
    async def search(body: SearchRequest, request: Request) -> SearchResponse:
        return await _run(request.app.state.engine, body)

    @app.get("/search", response_model=SearchResponse)
    async def search_get(
        request: Request,
        q: Annotated[str, Query(description="The question or search terms.")],
        mode: Mode = "basic",
        max_results: int = 5,
    ) -> SearchResponse:
        try:
            body = SearchRequest(query=q, mode=mode, max_results=max_results)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors(include_url=False)) from exc
        return await _run(request.app.state.engine, body)

    return app


async def _run(engine: SearchEngine, body: SearchRequest) -> SearchResponse:
    try:
        return await engine.search(body)
    except SearchProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


def _log_warmup_failure(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.error("Could not load the reranker model: %s", task.exception())


def run_server(settings: Settings, host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(create_app(settings), host=host, port=port)
