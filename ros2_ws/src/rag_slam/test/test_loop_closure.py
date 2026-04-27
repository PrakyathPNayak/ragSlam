"""Tests for the submap-emitting ingestor and the loop-closure detector."""

from __future__ import annotations

import math
import unittest

from rag_slam.embedders import ScanContextEmbedder
from rag_slam.embeddings import HashProjectionEmbedder
from rag_slam.loop_closure import LoopClosureConfig, LoopClosureDetector
from rag_slam.map_ingestor import MapIngestor
from rag_slam.rag_store import InMemoryRagStore
from rag_slam.types import Submap


class MapIngestorSubmapModeTests(unittest.TestCase):
    def test_first_call_always_emits(self) -> None:
        ing = MapIngestor(HashProjectionEmbedder(8), InMemoryRagStore(),
                          min_travel_distance=1.0)
        sm = ing.maybe_emit_submap([0.1, 0.2], pose=(0.0, 0.0, 0.0), timestamp=0.0)
        self.assertIsNotNone(sm)
        assert sm is not None
        self.assertEqual(sm.pose, (0.0, 0.0, 0.0))
        self.assertEqual(sm.lidar_features, (0.1, 0.2))

    def test_emits_after_min_travel(self) -> None:
        ing = MapIngestor(HashProjectionEmbedder(8), InMemoryRagStore(),
                          min_travel_distance=1.0)
        ing.maybe_emit_submap([0.0], pose=(0.0, 0.0, 0.0), timestamp=0.0)
        # Move 0.5 m — must NOT emit.
        self.assertIsNone(
            ing.maybe_emit_submap([0.0], pose=(0.5, 0.0, 0.0), timestamp=1.0)
        )
        # Move past 1.0 m — must emit.
        sm = ing.maybe_emit_submap([0.0], pose=(1.1, 0.0, 0.0), timestamp=2.0)
        self.assertIsNotNone(sm)

    def test_reset_forces_emission(self) -> None:
        ing = MapIngestor(HashProjectionEmbedder(8), InMemoryRagStore(),
                          min_travel_distance=10.0)
        ing.maybe_emit_submap([0.0], pose=(0.0, 0.0, 0.0), timestamp=0.0)
        self.assertIsNone(
            ing.maybe_emit_submap([0.0], pose=(0.5, 0.0, 0.0), timestamp=1.0)
        )
        ing.reset_submap_trigger()
        self.assertIsNotNone(
            ing.maybe_emit_submap([0.0], pose=(0.5, 0.0, 0.0), timestamp=2.0)
        )

    def test_negative_min_travel_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MapIngestor(HashProjectionEmbedder(8), InMemoryRagStore(),
                        min_travel_distance=-0.1)

    def test_pose_must_have_x_and_y(self) -> None:
        ing = MapIngestor(HashProjectionEmbedder(8), InMemoryRagStore())
        with self.assertRaises(ValueError):
            ing.maybe_emit_submap([0.0], pose=(0.0,), timestamp=0.0)


class LoopClosureDetectorTests(unittest.TestCase):
    def _make_detector(self, **cfg_overrides) -> LoopClosureDetector:
        defaults = dict(
            top_k=5,
            recent_window=2,
            max_pose_distance=2.0,
            min_score=0.9,
        )
        defaults.update(cfg_overrides)
        cfg = LoopClosureConfig(**defaults)
        return LoopClosureDetector(
            HashProjectionEmbedder(dim=64),
            InMemoryRagStore(),
            cfg,
        )

    @staticmethod
    def _submap(t: float, x: float, y: float, features: list[float]) -> Submap:
        return Submap(
            timestamp=t,
            pose=(x, y, 0.0),
            lidar_features=tuple(features),
        )

    def test_first_submap_has_no_match(self) -> None:
        det = self._make_detector()
        sid, cand = det.ingest_submap(self._submap(0.0, 0.0, 0.0, [1.0, 2.0]))
        self.assertEqual(sid, 0)
        self.assertIsNone(cand)

    def test_recent_window_blocks_self_match(self) -> None:
        det = self._make_detector(recent_window=10)  # everything is "recent"
        det.ingest_submap(self._submap(0.0, 0.0, 0.0, [1.0, 2.0]))
        # Same place, slightly later — would otherwise match perfectly.
        _, cand = det.ingest_submap(self._submap(1.0, 0.1, 0.0, [1.0, 2.0]))
        self.assertIsNone(cand)

    def test_loop_closure_detected_on_revisit(self) -> None:
        det = self._make_detector()
        # Build a 5-stop trajectory that visits A, B, C, D, then returns to A.
        trajectory = [
            (0.0, 0.0, 0.0, [1.0, 2.0]),   # A
            (1.0, 5.0, 0.0, [9.0, 9.0]),   # B
            (2.0, 5.0, 5.0, [3.0, 3.0]),   # C
            (3.0, 0.0, 5.0, [7.0, 7.0]),   # D
            (4.0, 0.1, 0.1, [1.0, 2.0]),   # back near A
        ]
        ids = []
        last_cand = None
        for t, x, y, f in trajectory:
            sid, cand = det.ingest_submap(self._submap(t, x, y, f))
            ids.append(sid)
            last_cand = cand
        self.assertIsNotNone(last_cand)
        assert last_cand is not None
        self.assertEqual(last_cand.query_id, ids[-1])
        self.assertEqual(last_cand.match_id, ids[0])
        self.assertGreaterEqual(last_cand.score, 0.9)
        # Relative pose should be very small (we returned ~0.1 m off A).
        rdx, rdy, _ = last_cand.rel_pose
        self.assertLess(math.hypot(rdx, rdy), 0.5)

    def test_geometric_filter_rejects_far_match(self) -> None:
        det = self._make_detector(max_pose_distance=0.5)
        det.ingest_submap(self._submap(0.0, 0.0, 0.0, [1.0, 2.0]))
        for i in range(1, 4):  # pad past the recent window
            det.ingest_submap(self._submap(float(i), 100.0 + i, 0.0, [9.0, 9.0]))
        # Same descriptor as A but far away in the map — must be rejected.
        _, cand = det.ingest_submap(
            self._submap(10.0, 50.0, 50.0, [1.0, 2.0])
        )
        self.assertIsNone(cand)

    def test_min_score_threshold(self) -> None:
        det = self._make_detector(min_score=0.999, recent_window=0)
        det.ingest_submap(self._submap(0.0, 0.0, 0.0, [1.0, 2.0]))
        # Different descriptor — similarity will be far below 0.999.
        _, cand = det.ingest_submap(self._submap(1.0, 0.1, 0.1, [9.9, -3.3]))
        self.assertIsNone(cand)

    def test_relative_pose_accounts_for_query_yaw(self) -> None:
        det = self._make_detector(recent_window=0, min_score=0.9)
        # Stored at (1, 0) facing east.
        det.ingest_submap(Submap(0.0, (1.0, 0.0, 0.0), (5.0, 5.0)))
        # Query at the origin facing north (yaw = +pi/2). The stored
        # match is +x in world frame, which is -y in the query frame.
        _, cand = det.ingest_submap(
            Submap(1.0, (0.0, 0.0, math.pi / 2.0), (5.0, 5.0))
        )
        self.assertIsNotNone(cand)
        assert cand is not None
        rdx, rdy, _ = cand.rel_pose
        self.assertAlmostEqual(rdx, 0.0, places=5)
        self.assertAlmostEqual(rdy, -1.0, places=5)

    def test_icp_rel_pose_uses_match_in_query_frame(self) -> None:
        """When ICP runs, ``cand.rel_pose`` must follow the same
        "match in query's frame" convention as the fallback path.

        Regression test for the source/target swap bug: an earlier
        revision returned the inverse transform whenever both clouds
        were available, which silently flipped the sign of every
        loop closure edge handed to the pose graph.
        """

        det = self._make_detector(recent_window=0, min_score=0.5)

        # Match's local cloud (axis-aligned square around itself).
        match_local = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
        # The same physical world points, but expressed in the query's
        # frame (query at origin, match 2 m east).
        query_local = [(x + 2.0, y) for (x, y) in match_local]

        match = Submap(
            timestamp=0.0,
            pose=(2.0, 0.0, 0.0),  # match 2 m east of query
            lidar_features=(1.0, 2.0),
            lidar_points=tuple(match_local),
        )
        query = Submap(
            timestamp=1.0,
            pose=(0.0, 0.0, 0.0),
            lidar_features=(1.0, 2.0),
            lidar_points=tuple(query_local),
        )

        det.ingest_submap(match)
        _, cand = det.ingest_submap(query)
        self.assertIsNotNone(cand)
        assert cand is not None
        # Match is at (+2, 0) in the world; query is at the origin
        # facing east → match expressed in query's frame is (+2, 0).
        rdx, rdy, _ = cand.rel_pose
        self.assertAlmostEqual(rdx, 2.0, places=2)
        self.assertAlmostEqual(rdy, 0.0, places=2)


class LoopClosureWithScanContextTests(unittest.TestCase):
    """End-to-end loop closure using raw 2-D LiDAR scans + ScanContext.

    These tests are the loop-4 acceptance criterion: the detector must
    correctly close a loop on **raw scan rings** (not hand-crafted
    descriptors), including when the revisit happens at a different yaw
    than the first visit. That second case is the failure mode that
    defeats the bootstrap :class:`HashProjectionEmbedder`.
    """

    @staticmethod
    def _scene_scan(
        scene: str, num_beams: int = 360, yaw_offset: int = 0
    ) -> list[float]:
        """Synthesise a 2-D LiDAR scan for one of a few canonical scenes.

        ``yaw_offset`` is in *beam indices* — a cyclic shift of the
        ranges array, equivalent to rotating the robot in place. This
        is exactly what would happen if the robot revisits a place
        facing a different direction than the first visit.
        """
        scans = {
            # Concentric rings at different radii — distinct enough that
            # ScanContext's ring key clearly separates them.
            "A": [2.0] * num_beams,
            "B": [6.0] * num_beams,
            "C": [10.0] * num_beams,
            "D": [4.0] * num_beams,
        }
        base = list(scans[scene])
        if yaw_offset:
            k = yaw_offset % num_beams
            base = base[k:] + base[:k]
        return base

    def _make_detector(self, **cfg_overrides) -> LoopClosureDetector:
        defaults = dict(
            top_k=5,
            recent_window=2,
            max_pose_distance=2.0,
            min_score=0.95,
        )
        defaults.update(cfg_overrides)
        return LoopClosureDetector(
            ScanContextEmbedder(num_rings=20, num_sectors=60),
            InMemoryRagStore(),
            LoopClosureConfig(**defaults),
        )

    def test_revisit_with_same_yaw_closes(self) -> None:
        det = self._make_detector()
        trajectory = [
            (0.0, 0.0, 0.0, 0.0, "A"),
            (1.0, 5.0, 0.0, 0.0, "B"),
            (2.0, 5.0, 5.0, 0.0, "C"),
            (3.0, 0.0, 5.0, 0.0, "D"),
            (4.0, 0.1, 0.1, 0.0, "A"),  # revisit A, same yaw
        ]
        ids = []
        last_cand = None
        for t, x, y, yaw, scene in trajectory:
            sm = Submap(
                timestamp=t,
                pose=(x, y, yaw),
                lidar_features=tuple(self._scene_scan(scene)),
            )
            sid, cand = det.ingest_submap(sm)
            ids.append(sid)
            last_cand = cand
        self.assertIsNotNone(last_cand)
        assert last_cand is not None
        self.assertEqual(last_cand.match_id, ids[0])
        self.assertGreaterEqual(last_cand.score, 0.95)

    def test_revisit_with_different_yaw_still_closes(self) -> None:
        """The hard case: same place, *different* heading on the revisit.

        With ``HashProjectionEmbedder`` this would fail (the ranges
        array is cyclically shifted, so the hash projection produces an
        uncorrelated vector). With ``ScanContextEmbedder`` the ring key
        is invariant under cyclic shift, so the closure must still fire.
        """
        det = self._make_detector()
        trajectory = [
            (0.0, 0.0, 0.0, 0.0, "A", 0),
            (1.0, 5.0, 0.0, 0.0, "B", 0),
            (2.0, 5.0, 5.0, 0.0, "C", 0),
            (3.0, 0.0, 5.0, 0.0, "D", 0),
            # Robot returns to A after a 90° turn (= 90 beam shift on a
            # 360-beam scan).
            (4.0, 0.1, 0.1, math.pi / 2.0, "A", 90),
        ]
        ids = []
        last_cand = None
        for t, x, y, yaw, scene, shift in trajectory:
            sm = Submap(
                timestamp=t,
                pose=(x, y, yaw),
                lidar_features=tuple(
                    self._scene_scan(scene, yaw_offset=shift)
                ),
            )
            sid, cand = det.ingest_submap(sm)
            ids.append(sid)
            last_cand = cand
        self.assertIsNotNone(
            last_cand,
            msg="ScanContext should close the loop despite the yaw change",
        )
        assert last_cand is not None
        self.assertEqual(last_cand.match_id, ids[0])
        self.assertGreaterEqual(last_cand.score, 0.99)

    def test_distinct_scenes_do_not_close(self) -> None:
        """A different scene visited near A must not falsely close to A."""
        det = self._make_detector(min_score=0.99, recent_window=0)
        det.ingest_submap(
            Submap(0.0, (0.0, 0.0, 0.0),
                   tuple(self._scene_scan("A")))
        )
        # Visit B near A — geometric filter would let it through, but
        # the descriptors are very different.
        _, cand = det.ingest_submap(
            Submap(1.0, (0.5, 0.5, 0.0),
                   tuple(self._scene_scan("B")))
        )
        self.assertIsNone(cand)


if __name__ == "__main__":
    unittest.main()
