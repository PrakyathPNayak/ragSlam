"""Map ingestion: turn sensor readings into RAG-store entries."""

from __future__ import annotations

from typing import Any, Sequence

from rag_slam.embeddings import Embedder
from rag_slam.rag_store import RagStore


class MapIngestor:
    """Converts ``(observation, pose, timestamp)`` triples into store entries.

    The ingestor is stateless except for the references it holds to the
    embedder and the store. Geometry-aware filtering / submap aggregation
    is intentionally not implemented in loop 1 — see ``.agent/next.md``.
    """

    def __init__(self, embedder: Embedder, store: RagStore) -> None:
        self._embedder = embedder
        self._store = store

    def ingest(
        self,
        observation: Sequence[float] | str,
        *,
        pose: Sequence[float] | None = None,
        timestamp: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int:
        """Embed ``observation`` and append it to the store.

        ``pose`` is expected to be ``(x, y, yaw)`` in the map frame.
        Returns the assigned entry id.
        """

        vector = self._embedder.embed(observation)
        metadata: dict[str, Any] = {}
        if pose is not None:
            metadata["pose"] = tuple(pose)
        if timestamp is not None:
            metadata["timestamp"] = float(timestamp)
        if extra:
            metadata.update(extra)
        return self._store.add(vector, metadata)
