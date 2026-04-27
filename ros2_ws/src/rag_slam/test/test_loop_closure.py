"""Tests for the submap-emitting ingestor and the loop-closure detector."""

from __future__ import annotations

import math
import unittest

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


if __name__ == "__main__":
    unittest.main()
