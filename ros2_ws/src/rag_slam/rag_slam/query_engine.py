"""Top-k retrieval with an optional geometric filter.

The geometric filter is the project's main lever against Embodied-RAG's
"retrieval quality bottleneck" (see ``docs/design.md``). In loop 1 we
ship a thin Euclidean pose-prior filter; loop 4+ should expand this with
proper uncertainty propagation.
"""

from __future__ import annotations

import math
from typing import Sequence

from rag_slam.embeddings import Embedder
from rag_slam.rag_store import QueryResult, RagStore


class QueryEngine:
    """Wraps a :class:`RagStore` with embedding + optional pose filtering."""

    def __init__(self, embedder: Embedder, store: RagStore) -> None:
        self._embedder = embedder
        self._store = store

    def query(
        self,
        observation: Sequence[float] | str,
        *,
        k: int = 5,
        pose_prior: Sequence[float] | None = None,
        max_pose_distance: float | None = None,
    ) -> list[QueryResult]:
        """Embed ``observation`` and return the top-``k`` similar entries.

        If ``pose_prior`` and ``max_pose_distance`` are both supplied,
        results whose stored ``pose`` is farther than ``max_pose_distance``
        from the prior are dropped *before* truncating to ``k``. This is
        the geometry-aware retrieval hook described in the design doc.
        """

        if k <= 0:
            return []
        vector = self._embedder.embed(observation)
        # Over-fetch when we plan to filter; the multiplier is a heuristic.
        fetch_k = k * 4 if (pose_prior is not None and max_pose_distance is not None) else k
        candidates = self._store.query(vector, k=fetch_k)

        if pose_prior is not None and max_pose_distance is not None:
            prior = tuple(pose_prior)
            filtered: list[QueryResult] = []
            for c in candidates:
                pose = c.entry.metadata.get("pose")
                if pose is None:
                    # Be lenient: entries without a pose pass the filter.
                    filtered.append(c)
                    continue
                if _pose_distance(prior, pose) <= max_pose_distance:
                    filtered.append(c)
            candidates = filtered

        return candidates[:k]


def _pose_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean distance over the translational components of two poses.

    Both inputs are expected to be ``(x, y, ...)``; any further components
    (e.g., yaw) are ignored at this layer.
    """

    if len(a) < 2 or len(b) < 2:
        return math.inf
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return math.sqrt(dx * dx + dy * dy)
