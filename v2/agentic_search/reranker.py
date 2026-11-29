"""Cross-encoder reranker: reads the query and a passage together and scores relevance."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Protocol

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    async def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Wraps ``sentence_transformers.CrossEncoder``; the model loads on first use."""

    def __init__(
        self,
        model_name: str,
        *,
        backend: str = "torch",
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._load_lock = threading.Lock()
        self._predict_lock = asyncio.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        with self._load_lock:
            if self._model is not None:
                return self._model
            from sentence_transformers import CrossEncoder

            try:
                self._model = CrossEncoder(self.model_name, backend=self.backend, device=self.device)
            except Exception as exc:
                if self.backend == "torch":
                    raise
                logger.warning(
                    "Could not load the %s backend (%s); falling back to torch. "
                    "Install 'sentence-transformers[onnx]' to use ONNX.",
                    self.backend,
                    exc,
                )
                self.backend = "torch"
                self._model = CrossEncoder(self.model_name, device=self.device)
            logger.info("Loaded reranker %s (%s backend)", self.model_name, self.backend)
            return self._model

    async def warmup(self) -> None:
        await asyncio.to_thread(self._load)

    async def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        model = await asyncio.to_thread(self._load)
        pairs = [(query, passage) for passage in passages]
        async with self._predict_lock:
            scores = await asyncio.to_thread(
                model.predict, pairs, batch_size=self.batch_size, show_progress_bar=False
            )
        return [float(s) for s in scores]
