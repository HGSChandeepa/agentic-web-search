"""Free, self-hosted web search for AI agents.

Quick start::

    import asyncio
    from agentic_search import SearchEngine

    async def main():
        async with SearchEngine() as engine:
            response = await engine.search("What is BM25?", mode="advanced")
            print(response.context)

    asyncio.run(main())
"""

from .config import Settings
from .models import Passage, SearchRequest, SearchResponse, SearchStats, Source
from .pipeline import SearchEngine
from .providers import SearchProviderError

__all__ = [
    "Passage",
    "SearchEngine",
    "SearchProviderError",
    "SearchRequest",
    "SearchResponse",
    "SearchStats",
    "Settings",
    "Source",
]
__version__ = "2.0.0"
