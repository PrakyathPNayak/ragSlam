"""Tests for the embedder factory and pose helpers in :mod:`rag_slam.rag_slam_node`.

The ROS node code itself can't be exercised without rclpy, but the
factory helper and pose-math helpers are plain Python and unit-testable.
Pinning them here means a typo'd ``embedder_type`` parameter or a sign
slip in ``_relative_pose_2d`` becomes a loud test failure rather than a
quiet runtime fall-through.
"""

from __future__ import annotations

import math
import unittest

from rag_slam.embedders import ScanContextEmbedder
from rag_slam.embeddings import HashProjectionEmbedder
from rag_slam.rag_slam_node import (
    _build_embedder,
    _invert_relative_pose_2d,
    _relative_pose_2d,
)


class BuildEmbedderTests(unittest.TestCase):
    def test_hash_default(self) -> None:
        emb = _build_embedder("hash")
        self.assertIsInstance(emb, HashProjectionEmbedder)
        self.assertEqual(emb.dim, 64)

    def test_hash_aliases(self) -> None:
        for alias in ("HASH", "Hash_Projection", "hashprojection"):
            with self.subTest(alias=alias):
                self.assertIsInstance(
                    _build_embedder(alias), HashProjectionEmbedder
                )

    def test_scan_context(self) -> None:
        emb = _build_embedder("scan_context")
        self.assertIsInstance(emb, ScanContextEmbedder)

    def test_scan_context_aliases(self) -> None:
        for alias in ("ScanContext", "SC", " scan_context  "):
            with self.subTest(alias=alias):
                self.assertIsInstance(
                    _build_embedder(alias), ScanContextEmbedder
                )

    def test_unknown_raises(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            _build_embedder("clip")
        # The error must be actionable — list valid choices.
        self.assertIn("hash", str(ctx.exception))
        self.assertIn("scan_context", str(ctx.exception))


class RelativePoseHelperTests(unittest.TestCase):
    """The node uses these to build pose-graph edges from world poses."""

    def test_relative_of_self_is_origin(self) -> None:
        a = (3.0, -2.0, 0.5)
        self.assertEqual(_relative_pose_2d(a, a), (0.0, 0.0, 0.0))

    def test_relative_axis_aligned(self) -> None:
        # A at origin facing east, B 1 m north — in A's frame B is at
        # (0, 1, 0).
        rel = _relative_pose_2d((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        self.assertAlmostEqual(rel[0], 0.0)
        self.assertAlmostEqual(rel[1], 1.0)
        self.assertAlmostEqual(rel[2], 0.0)

    def test_relative_accounts_for_yaw(self) -> None:
        # A at origin facing north (yaw = π/2), B 1 m east in world.
        # In A's frame B is at (0, -1, -π/2).
        rel = _relative_pose_2d((0.0, 0.0, math.pi / 2.0),
                                (1.0, 0.0, 0.0))
        self.assertAlmostEqual(rel[0], 0.0, places=10)
        self.assertAlmostEqual(rel[1], -1.0, places=10)
        self.assertAlmostEqual(rel[2], -math.pi / 2.0, places=10)

    def test_invert_round_trip(self) -> None:
        """``invert(invert(z)) == z`` for any 2-D relative pose."""
        for z in [
            (1.0, 0.0, 0.0),
            (0.5, -0.3, 0.8),
            (-2.0, 1.0, math.pi / 3.0),
            (0.0, 0.0, math.pi),  # boundary case
        ]:
            with self.subTest(z=z):
                back = _invert_relative_pose_2d(_invert_relative_pose_2d(z))
                self.assertAlmostEqual(back[0], z[0], places=10)
                self.assertAlmostEqual(back[1], z[1], places=10)
                # Yaw needs wrap-aware comparison.
                d = ((back[2] - z[2] + math.pi) % (2 * math.pi)) - math.pi
                self.assertAlmostEqual(d, 0.0, places=10)

    def test_invert_matches_swapped_relative(self) -> None:
        """``invert(rel(a, b)) == rel(b, a)``."""
        a = (1.0, 2.0, 0.3)
        b = (4.0, -1.0, -0.7)
        ab = _relative_pose_2d(a, b)
        ba = _relative_pose_2d(b, a)
        inv = _invert_relative_pose_2d(ab)
        self.assertAlmostEqual(inv[0], ba[0], places=10)
        self.assertAlmostEqual(inv[1], ba[1], places=10)
        d = ((inv[2] - ba[2] + math.pi) % (2 * math.pi)) - math.pi
        self.assertAlmostEqual(d, 0.0, places=10)


if __name__ == "__main__":
    unittest.main()
