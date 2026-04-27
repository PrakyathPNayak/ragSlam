"""Map ingestion: turn sensor readings into RAG-store entries."""

from __future__ import annotations

import math
from typing import Any, Sequence

from rag_slam.embeddings import Embedder
from rag_slam.rag_store import RagStore
from rag_slam.types import Submap


class MapIngestor:
    """Converts ``(observation, pose, timestamp)`` triples into store entries.

    Two modes are offered:

    * :meth:`ingest` — append every observation. Cheap; best when each
      tick is already information-dense (e.g., one call per local submap
      built upstream).
    * :meth:`maybe_emit_submap` — distance-triggered submap mode. The
      ingestor accumulates the most recent observation and pose, and
      returns a :class:`~rag_slam.types.Submap` only once the robot has
      travelled at least ``min_travel_distance`` metres since the last
      emission. The returned :class:`Submap` is **not** auto-inserted
      into the store; the caller (typically a
      :class:`~rag_slam.loop_closure.LoopClosureDetector`) does that so
      the assigned id can be tracked.
    """

    def __init__(
        self,
        embedder: Embedder,
        store: RagStore,
        *,
        min_travel_distance: float = 1.0,
    ) -> None:
        if min_travel_distance < 0.0:
            raise ValueError("min_travel_distance must be non-negative")
        self._embedder = embedder
        self._store = store
        self._min_travel = min_travel_distance
        self._last_emit_pose: tuple[float, float, float] | None = None

    # ------------------------------------------------------------------
    # simple per-tick ingestion (loop 1)
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # distance-triggered submap mode (loop 2)
    # ------------------------------------------------------------------

    @property
    def min_travel_distance(self) -> float:
        return self._min_travel

    def reset_submap_trigger(self) -> None:
        """Forget the last-emit pose so the next call always emits."""
        self._last_emit_pose = None

    def maybe_emit_submap(
        self,
        lidar_features: Sequence[float],
        *,
        pose: Sequence[float],
        timestamp: float,
        image_features: Sequence[float] | None = None,
        text_descriptor: str | None = None,
        lidar_points: Sequence[tuple[float, float]] | None = None,
    ) -> Submap | None:
        """Return a :class:`Submap` if the robot has travelled far enough.

        The first call after construction (or after
        :meth:`reset_submap_trigger`) always emits. Subsequent calls emit
        only once the planar Euclidean distance from the previous
        emission's pose exceeds ``min_travel_distance``.
        """

        pose_t = _as_pose(pose)

        if self._last_emit_pose is not None:
            dx = pose_t[0] - self._last_emit_pose[0]
            dy = pose_t[1] - self._last_emit_pose[1]
            if math.sqrt(dx * dx + dy * dy) < self._min_travel:
                return None

        self._last_emit_pose = pose_t
        return Submap(
            timestamp=float(timestamp),
            pose=pose_t,
            lidar_features=tuple(float(x) for x in lidar_features),
            image_features=(
                tuple(float(x) for x in image_features)
                if image_features is not None
                else None
            ),
            text_descriptor=text_descriptor,
            lidar_points=(
                tuple((float(x), float(y)) for x, y in lidar_points)
                if lidar_points is not None
                else None
            ),
        )


def _as_pose(pose: Sequence[float]) -> tuple[float, float, float]:
    if len(pose) < 2:
        raise ValueError("pose must have at least (x, y) components")
    x = float(pose[0])
    y = float(pose[1])
    yaw = float(pose[2]) if len(pose) >= 3 else 0.0
    return (x, y, yaw)
