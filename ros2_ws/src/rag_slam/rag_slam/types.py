"""Shared dataclasses for ragSlam.

These types live in their own module to avoid circular imports between
the ingestor, the store, and the loop-closure detector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class Submap:
    """A local snapshot of the world at a point along the trajectory.

    Attributes
    ----------
    timestamp:
        Acquisition time (seconds, ROS clock).
    pose:
        Estimated robot pose in the map frame as ``(x, y, yaw)``.
    lidar_features:
        A flat sequence of floats summarizing the LiDAR scan(s) accumulated
        for this submap. The exact representation is the embedder's
        responsibility — the detector treats it opaquely.
    image_features:
        Optional image-derived feature vector. ``None`` if no camera was
        configured.
    text_descriptor:
        Optional human-readable / LLM-friendly description of the place.
        Useful both for debugging and as an additional retrieval channel.
    """

    timestamp: float
    pose: tuple[float, float, float]
    lidar_features: tuple[float, ...]
    image_features: tuple[float, ...] | None = None
    text_descriptor: str | None = None
    lidar_points: tuple[tuple[float, float], ...] | None = None
    """Optional raw 2-D Cartesian LiDAR points in the robot frame.
    When present they are used by the loop-closure detector to
    geometrically verify candidate matches via ICP. ``None`` keeps the
    detector in pure-embedder mode (back-compat with loop 1–7)."""


@dataclass(frozen=True)
class LoopClosureCandidate:
    """A proposed loop closure between two stored submaps.

    Attributes
    ----------
    query_id:
        Id of the freshly-inserted submap entry that triggered the query.
    match_id:
        Id of the older submap the detector believes is the same place.
    score:
        Similarity score returned by the RAG store (cosine similarity in
        ``[-1, 1]``; higher is better).
    rel_pose:
        Relative pose of the match expressed in the query's frame as
        ``(dx, dy, dyaw)``. In loop 2 this is computed from the stored
        pose estimates only — a real implementation would refine this via
        scan matching.
    """

    query_id: int
    match_id: int
    score: float
    rel_pose: tuple[float, float, float] = field(default=(0.0, 0.0, 0.0))
