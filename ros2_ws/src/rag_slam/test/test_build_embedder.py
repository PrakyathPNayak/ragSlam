"""Tests for the embedder factory in :mod:`rag_slam.rag_slam_node`.

The ROS node code itself can't be exercised without rclpy, but the
factory helper is plain Python and unit-testable. Pinning its dispatch
behaviour here means a typo'd ``embedder_type`` parameter in a launch
file becomes a loud test failure rather than a quiet runtime fall-through.
"""

from __future__ import annotations

import unittest

from rag_slam.embedders import ScanContextEmbedder
from rag_slam.embeddings import HashProjectionEmbedder
from rag_slam.rag_slam_node import _build_embedder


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


if __name__ == "__main__":
    unittest.main()
