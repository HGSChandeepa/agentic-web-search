"""Optional headless Chromium for pages that only show content after JavaScript runs.

Disabled by default. Enable with AGENTIC_SEARCH_BROWSER_FALLBACK=true after
running 'pip install playwright' and 'playwright install chromium'.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)


class BrowserRenderer:
    def __init__(self, user_agent: str, timeout: float = 8.0, max_pages: int = 2) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self._semaphore = asyncio.Semaphore(max_pages)
        self._start_lock = asyncio.Lock()
        self._playwright: Any = None
        self._browser: Any = None
        self.available = True

    async def _ensure_browser(self) -> bool:
        if self._browser is not None:
            return True
        if not self.available:
            return False
        async with self._start_lock:
            if self._browser is not None:
                return True
            try:
                from playwright.async_api import async_playwright
            except ImportError:
                logger.warning("Browser fallback disabled: run 'pip install playwright'.")
                self.available = False
                return False
            try:
                self._playwright = await async_playwright().start()
                self._browser = await self._playwright.chromium.launch(headless=True)
            except Exception as exc:
                logger.warning(
                    "Browser fallback disabled, Chromium failed to start (%s). "
                    "Run 'playwright install chromium'.",
                    exc,
                )
                self.available = False
                await self._stop_playwright()
                return False
        return True

    async def render(self, url: str) -> str | None:
        """Fully rendered HTML of ``url``, or None on any failure."""
        if not await self._ensure_browser():
            return None
        async with self._semaphore:
            context = None
            try:
                context = await self._browser.new_context(user_agent=self.user_agent)
                page = await context.new_page()
                await page.goto(url, wait_until="domcontentloaded", timeout=self.timeout * 1000)
                try:
                    await page.wait_for_load_state("networkidle", timeout=min(3.0, self.timeout) * 1000)
                except Exception:
                    pass
                return await page.content()
            except Exception as exc:
                logger.debug("Browser render failed for %s: %s", url, exc)
                return None
            finally:
                if context is not None:
                    try:
                        await context.close()
                    except Exception:
                        pass

    async def close(self) -> None:
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None
        await self._stop_playwright()

    async def _stop_playwright(self) -> None:
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            self._playwright = None
