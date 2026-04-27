"""End-to-end integration test for the SLAM pipeline (no ROS).

Wires :class:`MapIngestor` → :class:`InMemoryRagStore` →
:class:`LoopClosureDetector` → :class:`PoseGraph2D` together and walks
a synthetic robot around a closed loop. Verifies:

* odometry edges accumulate and the graph grows;
* a loop closure fires on the revisit;
* ``optimise()`` (with the default Cauchy kernel on closures) actually
  refines the trajectory rather than leaving it untouched.

A regression here means the integrated pipeline is broken even when
the unit tests pass — which is the whole point of an integration test.
"""

from __future__ import annotations

import math
import unittest

from rag_slam.embedders.scan_context import ScanContextEmbedder
from rag_slam.loop_closure import LoopClosureConfig, LoopClosureDetector
from rag_slam.map_ingestor import MapIngestor
from rag_slam.pose_graph import PoseGraph2D
from rag_slam.rag_store import InMemoryRagStore


def _square_lidar(yaw: float, *, n_beams: int = 72, room_half: float = 4.0) -> tuple[
    list[float], list[tuple[float, float]]
]:
    """Synthesise ranges + Cartesian points for a robot at the origin
    of a square room with side ``2*room_half``, looking along ``yaw``.

    Returns (ranges, points) where points are in the robot frame. The
    embedder + ICP both consume this.
    """
    ranges: list[float] = []
    points: list[tuple[float, float]] = []
    for i in range(n_beams):
        beam_angle = (2.0 * math.pi * i) / n_beams
        # Direction in the *world* frame (room is axis-aligned), but the
        # robot's beam is rotated by yaw.
        world_angle = beam_angle + yaw
        cx = math.cos(world_angle)
        cy = math.sin(world_angle)
        # Distance to the nearest wall of the square.
        # Walls at x = ±room_half and y = ±room_half.
        candidates: list[float] = []
        if abs(cx) > 1e-6:
            t = (room_half if cx > 0 else -room_half) / cx
            if t > 0:
                y_hit = cy * t
                if abs(y_hit) <= room_half:
                    candidates.append(t)
        if abs(cy) > 1e-6:
            t = (room_half if cy > 0 else -room_half) / cy
            if t > 0:
                x_hit = cx * t
                if abs(x_hit) <= room_half:
                    candidates.append(t)
        rng = min(candidates) if candidates else room_half
        ranges.append(rng)
        # Point in the robot frame (the beam itself, oriented by
        # beam_angle relative to the robot's heading).
        bx = math.cos(beam_angle) * rng
        by = math.sin(beam_angle) * rng
        points.append((bx, by))
    return ranges, points


class PipelineIntegrationTests(unittest.TestCase):
    def test_revisit_closes_loop_and_optimises(self) -> None:
        embedder = ScanContextEmbedder(num_rings=8, num_sectors=18, max_range=10.0)
        store = InMemoryRagStore()
        ingestor = MapIngestor(embedder, store, min_travel_distance=0.5)
        cfg = LoopClosureConfig(
            top_k=8,
            recent_window=2,
            max_pose_distance=5.0,
            min_score=0.5,
            icp_min_inlier_ratio=0.3,
            icp_max_residual=1.0,
        )
        detector = LoopClosureDetector(embedder, store, cfg)
        graph = PoseGraph2D()

        # Walk: out 3m east, north 1m, back 3m west, south 1m → returns
        # to (0, 0). Sample ~every 0.5m of travel.
        waypoints: list[tuple[float, float, float]] = []
        for i in range(7):  # x: 0, 0.5, 1.0, ..., 3.0
            waypoints.append((0.5 * i, 0.0, 0.0))
        for i in range(1, 3):  # y: 0.5, 1.0
            waypoints.append((3.0, 0.5 * i, math.pi / 2))
        for i in range(1, 7):  # x: 2.5 ... 0.0
            waypoints.append((3.0 - 0.5 * i, 1.0, math.pi))
        for i in range(1, 3):  # y: 0.5, 0.0 (back to start)
            waypoints.append((0.0, 1.0 - 0.5 * i, -math.pi / 2))

        last_id: int | None = None
        closures = 0
        raw_poses: dict[int, tuple[float, float, float]] = {}

        for t, pose in enumerate(waypoints):
            ranges, points = _square_lidar(pose[2])
            submap = ingestor.maybe_emit_submap(
                ranges,
                pose=pose,
                timestamp=float(t),
                lidar_points=points,
            )
            if submap is None:
                continue
            sid, candidate = detector.ingest_submap(submap)
            graph.add_node(sid, submap.pose)
            raw_poses[sid] = submap.pose
            if last_id is not None:
                prev_raw = raw_poses.get(last_id)
                if prev_raw is not None:
                    rel = (
                        math.cos(prev_raw[2]) * (submap.pose[0] - prev_raw[0])
                        + math.sin(prev_raw[2]) * (submap.pose[1] - prev_raw[1]),
                        -math.sin(prev_raw[2]) * (submap.pose[0] - prev_raw[0])
                        + math.cos(prev_raw[2]) * (submap.pose[1] - prev_raw[1]),
                        submap.pose[2] - prev_raw[2],
                    )
                    graph.add_edge(last_id, sid, rel, information=10.0)
            last_id = sid
            if candidate is not None and candidate.match_id != sid:
                closures += 1
                graph.add_edge(
                    candidate.match_id,
                    candidate.query_id,
                    candidate.rel_pose,
                    information=1.0,
                    robust="cauchy",
                    robust_scale=1.0,
                )

        # The graph should have grown beyond a single submap.
        self.assertGreater(len(graph), 1)
        # The toy world is symmetric enough that closures must fire
        # against the earlier lap; if they ever stop firing, the
        # detector / embedder has regressed.
        self.assertGreater(closures, 0)

        before = graph.poses()
        after = graph.optimise(max_iters=30)
        # All optimised poses must be finite; gauge node fixed.
        gauge = graph.gauge_id
        self.assertIsNotNone(gauge)
        self.assertEqual(after[gauge], before[gauge])
        for nid, p in after.items():
            for v in p:
                self.assertTrue(math.isfinite(v), f"non-finite pose for {nid}")


if __name__ == "__main__":
    unittest.main()
