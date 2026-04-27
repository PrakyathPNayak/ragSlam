"""Loop-closure detection expressed as a RAG query.

This is the core demonstration of the project's thesis: the only "SLAM"
operation we ship is ``store.query(embed(submap))`` plus a thin
geometric / temporal sanity check on the results.

Pipeline
--------
1. The caller hands us a fresh :class:`~rag_slam.types.Submap`.
2. We embed its descriptors and insert it into the store; this gives the
   submap a stable id we can reference in the closure record.
3. We query the store for the top-``k`` most-similar entries.
4. We drop the submap itself and any neighbour whose stored id is within
   ``recent_window`` of the query id (the robot's current trajectory) —
   otherwise every query trivially "closes" with the previous tick.
5. We drop candidates whose stored pose is **further** than
   ``max_pose_distance`` from the query's pose. This is the geometric
   plausibility filter; ``None`` disables it.
6. We require the top remaining candidate to clear ``min_score``.
7. We return a :class:`~rag_slam.types.LoopClosureCandidate` with the
   relative pose computed from the two stored poses.

What's deliberately *not* here (left for loop 3+):
- Real feature-based geometric verification (RANSAC over LiDAR/visual
  correspondences).
- Pose-graph optimization using accepted closures.
- Probabilistic rejection (e.g., Mahalanobis distance over odometry
  covariance).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from rag_slam.embeddings import Embedder
from rag_slam.rag_store import RagStore
from rag_slam.types import LoopClosureCandidate, Submap


@dataclass(frozen=True)
class LoopClosureConfig:
    """Tunables for :class:`LoopClosureDetector`.

    Defaults are chosen to be conservative — false positives are far more
    damaging to a SLAM system than false negatives.
    """

    top_k: int = 5
    """How many neighbours to retrieve from the store before filtering."""

    recent_window: int = 5
    """Reject matches whose id is within this many of the query id.
    Prevents trivial self-matches against the just-inserted submap and a
    handful of its immediate predecessors along the trajectory."""

    max_pose_distance: float | None = None
    """If set, drop candidates whose stored pose is farther than this
    Euclidean distance from the query pose. ``None`` disables the
    geometric filter (useful for kidnapped-robot / global relocalization
    scenarios)."""

    min_score: float = 0.85
    """Minimum cosine similarity for a candidate to be accepted."""

    icp_min_inlier_ratio: float = 0.4
    """Reject the closure if 2-D ICP between stored point clouds finds
    fewer than this fraction of the source points have a target
    correspondence within ``icp_max_correspondence_distance``. Only
    enforced when *both* the query and candidate have ``points`` stored
    in metadata."""

    icp_max_residual: float = 0.25
    """Reject the closure if the mean post-ICP point-pair residual
    exceeds this many metres. Only enforced when ICP is run."""

    icp_max_correspondence_distance: float = 0.6
    """Per-iteration maximum nearest-neighbour distance ICP will
    consider; samples beyond this are treated as outliers."""

    icp_max_iter: int = 25
    """ICP iteration cap. Pure-python ICP is O(n*m) per iter."""


class LoopClosureDetector:
    """Inserts new submaps and reports loop closures via store queries."""

    def __init__(
        self,
        embedder: Embedder,
        store: RagStore,
        config: LoopClosureConfig | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._config = config or LoopClosureConfig()

    @property
    def config(self) -> LoopClosureConfig:
        return self._config

    def ingest_submap(self, submap: Submap) -> tuple[int, LoopClosureCandidate | None]:
        """Insert ``submap`` and try to close a loop against prior entries.

        Returns ``(submap_id, candidate)``. ``candidate`` is ``None`` when
        no neighbour passes the filters.
        """

        descriptor = self._descriptor_for(submap)
        vector = self._embedder.embed(descriptor)

        metadata = {
            "pose": submap.pose,
            "timestamp": submap.timestamp,
            "kind": "submap",
        }
        if submap.text_descriptor is not None:
            metadata["text"] = submap.text_descriptor
        points = getattr(submap, "lidar_points", None)
        if points:
            metadata["points"] = tuple((float(x), float(y)) for x, y in points)

        submap_id = self._store.add(vector, metadata)

        candidate = self._best_match(submap_id, submap, vector)
        return submap_id, candidate

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _descriptor_for(self, submap: Submap) -> tuple[float, ...]:
        """Concatenate available feature channels into a single vector.

        The embedder treats this as opaque — it only matters that the
        same place produces the same descriptor on revisit.
        """
        parts: list[float] = list(submap.lidar_features)
        if submap.image_features is not None:
            parts.extend(submap.image_features)
        return tuple(parts)

    def _best_match(
        self,
        query_id: int,
        query: Submap,
        query_vector: list[float],
    ) -> LoopClosureCandidate | None:
        cfg = self._config
        results = self._store.query(query_vector, k=cfg.top_k)

        for r in results:
            entry_id = r.entry.id

            # Skip the query itself and its trajectory neighbours.
            if abs(entry_id - query_id) <= cfg.recent_window:
                continue

            stored_pose = r.entry.metadata.get("pose")
            if stored_pose is None:
                # No pose attached — we cannot geometrically verify, so we
                # require an exceptionally high similarity to accept.
                if r.score < max(cfg.min_score, 0.95):
                    continue
                rel = (0.0, 0.0, 0.0)
            else:
                # Geometric plausibility filter.
                if cfg.max_pose_distance is not None:
                    if _xy_distance(query.pose, stored_pose) > cfg.max_pose_distance:
                        continue
                rel = _relative_pose(query.pose, stored_pose)

            if r.score < cfg.min_score:
                # Results are sorted descending by score; nothing further
                # will pass either.
                return None

            # Geometric verification via 2-D ICP. Requires raw points on
            # both the query and the candidate; if either is missing we
            # accept based on the cosine score + pose-distance gate
            # (back-compat with submaps ingested before lidar_points
            # was wired through).
            query_points = getattr(query, "lidar_points", None)
            stored_points = r.entry.metadata.get("points")
            if query_points and stored_points:
                from rag_slam.icp import icp_2d
                # Initial guess: relative pose from odom estimates.
                if stored_pose is not None:
                    init = _relative_pose(query.pose, stored_pose)
                else:
                    init = (0.0, 0.0, 0.0)
                # ICP convention: applying ``rel_pose`` to ``source``
                # aligns it with ``target``. We pass ``stored`` as source
                # and ``query`` as target so the returned transform
                # matches the rest of this module's convention —
                # "match in query's frame" — and the ``init`` above is
                # already in that frame.
                try:
                    icp = icp_2d(
                        stored_points,
                        query_points,
                        initial_guess=init,
                        max_iter=cfg.icp_max_iter,
                        max_correspondence_distance=cfg.icp_max_correspondence_distance,
                    )
                except ValueError:
                    # Empty cloud — fall back to score-only acceptance.
                    icp = None
                if icp is not None:
                    if (
                        icp.inlier_ratio < cfg.icp_min_inlier_ratio
                        or icp.residual > cfg.icp_max_residual
                    ):
                        # Cosine said yes, geometry said no — keep
                        # looking down the result list rather than
                        # returning None, in case a lower-score
                        # candidate verifies.
                        continue
                    rel = icp.rel_pose

            return LoopClosureCandidate(
                query_id=query_id,
                match_id=entry_id,
                score=r.score,
                rel_pose=rel,
            )

        return None


# ----------------------------------------------------------------------
# pose helpers
# ----------------------------------------------------------------------


def _xy_distance(
    a: tuple[float, float, float],
    b: Sequence[float] | None,
) -> float:
    """Euclidean distance over the (x, y) components of two poses.

    ``b`` is intentionally permissive: it comes from
    ``MemoryEntry.metadata.get("pose")``, so it may be ``None`` or any
    ``Sequence[float]`` of length ≥ 2.
    """
    if b is None or len(b) < 2:
        return math.inf
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return math.sqrt(dx * dx + dy * dy)


def _relative_pose(
    query: tuple[float, float, float],
    match: Sequence[float] | None,
) -> tuple[float, float, float]:
    """Pose of ``match`` expressed in the frame of ``query``.

    Both inputs are 2D poses ``(x, y, yaw)`` in the same map frame.
    ``match`` is permissive (``None`` or any ``Sequence[float]`` of
    length ≥ 2) for the same reason as :func:`_xy_distance`.
    """
    if match is None or len(match) < 2:
        return (0.0, 0.0, 0.0)
    qx, qy, qyaw = query
    mx, my = match[0], match[1]
    myaw = match[2] if len(match) >= 3 else 0.0
    dx_world = mx - qx
    dy_world = my - qy
    cos_q = math.cos(-qyaw)
    sin_q = math.sin(-qyaw)
    dx = cos_q * dx_world - sin_q * dy_world
    dy = sin_q * dx_world + cos_q * dy_world
    dyaw = _wrap_angle(myaw - qyaw)
    return (dx, dy, dyaw)


def _wrap_angle(a: float) -> float:
    """Wrap an angle in radians to ``(-pi, pi]``."""
    while a > math.pi:
        a -= 2.0 * math.pi
    while a <= -math.pi:
        a += 2.0 * math.pi
    return a
