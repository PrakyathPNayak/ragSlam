"""Tests for :class:`rag_slam.embedders.ScanContextEmbedder`.

The mandatory check is **rotation invariance**: a cyclic shift of the
input ranges (= a yaw rotation of the robot in place) must leave the
embedding unchanged. The other tests pin behaviour around discriminative
power, validation, and the textual-query fallback.
"""

from __future__ import annotations

import math
import random
import unittest

from rag_slam.embedders import ScanContextEmbedder
from rag_slam.embeddings import cosine_similarity


def _ring_world_scan(num_beams: int, base_range: float) -> list[float]:
    """A scan of a perfectly circular wall at ``base_range`` metres."""
    return [base_range] * num_beams


def _corridor_scan(num_beams: int, half_width: float, length: float) -> list[float]:
    """Rough 2-D scan of a long corridor along the +x axis.

    Beam ``j`` looks in azimuth ``2π·j/N``. Range = distance to the
    nearer of the two parallel walls (at ``y = ±half_width``) or to the
    end-cap (at ``x = ±length``), whichever is closer along that
    direction.
    """
    out: list[float] = []
    for j in range(num_beams):
        theta = 2.0 * math.pi * j / num_beams
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        candidates: list[float] = []
        if abs(sin_t) > 1e-9:
            t = half_width / abs(sin_t)
            candidates.append(t)
        if abs(cos_t) > 1e-9:
            t = length / abs(cos_t)
            candidates.append(t)
        out.append(min(candidates) if candidates else 0.0)
    return out


def _cyclic_shift(seq: list[float], k: int) -> list[float]:
    """Rotate ``seq`` left by ``k`` positions."""
    n = len(seq)
    k = k % n
    return seq[k:] + seq[:k]


class ScanContextEmbedderTests(unittest.TestCase):
    def test_dim_matches_num_rings(self) -> None:
        emb = ScanContextEmbedder(num_rings=20, num_sectors=60)
        self.assertEqual(emb.dim, 20)
        v = emb.embed([1.0] * 360)
        self.assertEqual(len(v), 20)

    def test_identical_scans_cosine_one(self) -> None:
        emb = ScanContextEmbedder()
        scan = _corridor_scan(360, half_width=2.0, length=10.0)
        a = emb.embed(scan)
        b = emb.embed(list(scan))  # different list object, same values
        self.assertAlmostEqual(cosine_similarity(a, b), 1.0, places=10)

    def test_rotation_invariant_under_cyclic_shift(self) -> None:
        """The mandatory rotation-invariance check (loop-4 acceptance criterion)."""
        emb = ScanContextEmbedder(num_rings=20, num_sectors=60)
        scan = _corridor_scan(360, half_width=2.0, length=10.0)
        base = emb.embed(scan)
        # Try a handful of non-trivial yaw rotations: 6° (1 sector wide),
        # 30°, 90°, 180°. All must produce the same embedding.
        for shift_deg in (6, 30, 90, 180):
            k = int(shift_deg / 360.0 * len(scan))
            rotated = _cyclic_shift(scan, k)
            v = emb.embed(rotated)
            with self.subTest(shift_deg=shift_deg):
                self.assertAlmostEqual(
                    cosine_similarity(base, v), 1.0, places=8
                )

    def test_structurally_different_scans_decorrelate(self) -> None:
        """Different geometries must produce different embeddings."""
        emb = ScanContextEmbedder(num_rings=20, num_sectors=60)
        # A: short ring world (close walls everywhere).
        # B: corridor (most beams hit the side walls at ~2 m, end-caps far).
        # C: long ring world (far walls everywhere).
        ring_close = _ring_world_scan(360, base_range=2.0)
        corridor = _corridor_scan(360, half_width=2.0, length=20.0)
        ring_far = _ring_world_scan(360, base_range=15.0)
        e_close = emb.embed(ring_close)
        e_corr = emb.embed(corridor)
        e_far = emb.embed(ring_far)
        # Each pair must clearly differ. We use 0.95 as the ceiling — well
        # below the ≈1.0 we get for identical scans.
        self.assertLess(cosine_similarity(e_close, e_corr), 0.95)
        self.assertLess(cosine_similarity(e_close, e_far), 0.95)
        self.assertLess(cosine_similarity(e_corr, e_far), 0.95)

    def test_random_scans_are_decorrelated(self) -> None:
        """Two independent random scans must produce different ring keys."""
        emb = ScanContextEmbedder(num_rings=32, num_sectors=60)
        rng_a = random.Random(1)
        rng_b = random.Random(2)
        scan_a = [rng_a.uniform(0.5, 30.0) for _ in range(720)]
        scan_b = [rng_b.uniform(0.5, 30.0) for _ in range(720)]
        sim = cosine_similarity(emb.embed(scan_a), emb.embed(scan_b))
        # Random scans share gross structure (uniform range distribution)
        # so they aren't orthogonal, but they MUST be distinguishable
        # from a scan vs itself (which is exactly 1.0).
        self.assertLess(sim, 0.999)

    def test_handles_invalid_returns(self) -> None:
        """NaN / inf / non-positive ranges must not crash or skew the embedding."""
        emb = ScanContextEmbedder(num_rings=8, num_sectors=16)
        # Add a few NaNs and infinities; the rest is a clean ring.
        scan = [5.0] * 100
        scan[10] = float("nan")
        scan[20] = float("inf")
        scan[30] = -1.0
        scan[40] = 0.0
        v = emb.embed(scan)
        self.assertEqual(len(v), 8)
        # Should still be a unit vector (dropped values just shrink the
        # contribution; L2 normalisation rescales).
        norm = math.sqrt(sum(x * x for x in v))
        self.assertAlmostEqual(norm, 1.0, places=10)

    def test_clips_above_max_range(self) -> None:
        emb = ScanContextEmbedder(num_rings=4, num_sectors=8, max_range=10.0)
        # All beams beyond max_range — should land in the outer ring,
        # producing a non-zero embedding.
        v = emb.embed([20.0] * 100)
        self.assertAlmostEqual(sum(x * x for x in v), 1.0, places=10)
        # The outermost ring (index 3) carries all the energy.
        self.assertAlmostEqual(v[3], 1.0, places=10)
        for i in range(3):
            self.assertAlmostEqual(v[i], 0.0, places=10)

    def test_string_input_falls_back_to_hash(self) -> None:
        emb = ScanContextEmbedder(num_rings=16, num_sectors=8)
        v1 = emb.embed("kitchen")
        v2 = emb.embed("kitchen")
        v3 = emb.embed("hallway")
        self.assertEqual(len(v1), 16)
        self.assertAlmostEqual(cosine_similarity(v1, v2), 1.0, places=10)
        self.assertLess(cosine_similarity(v1, v3), 0.99)

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            ScanContextEmbedder(num_rings=0)
        with self.assertRaises(ValueError):
            ScanContextEmbedder(num_sectors=0)
        with self.assertRaises(ValueError):
            ScanContextEmbedder(max_range=0.0)
        with self.assertRaises(ValueError):
            ScanContextEmbedder(max_range=-5.0)
        with self.assertRaises(ValueError):
            ScanContextEmbedder(feature_mode="bogus")

    def test_rich_mode_dim_is_four_times_rings(self) -> None:
        emb = ScanContextEmbedder(
            num_rings=20, num_sectors=60, feature_mode="rich"
        )
        self.assertEqual(emb.dim, 80)
        v = emb.embed([5.0] * 360)
        self.assertEqual(len(v), 80)

    def test_rich_mode_rotation_invariant(self) -> None:
        emb = ScanContextEmbedder(
            num_rings=20, num_sectors=60, max_range=10.0, feature_mode="rich"
        )
        scan = _corridor_scan(360, half_width=2.0, length=8.0)
        base = emb.embed(scan)
        for shift_deg in (6, 30, 90, 180):
            k = int(shift_deg / 360.0 * len(scan))
            rotated = _cyclic_shift(scan, k)
            v = emb.embed(rotated)
            with self.subTest(shift_deg=shift_deg):
                self.assertAlmostEqual(
                    cosine_similarity(base, v), 1.0, places=8
                )

    def test_rich_mode_distinguishes_distinct_scenes(self) -> None:
        emb = ScanContextEmbedder(
            num_rings=20, num_sectors=60, max_range=10.0, feature_mode="rich"
        )
        ring_close = _ring_world_scan(360, base_range=2.0)
        ring_far = _ring_world_scan(360, base_range=8.0)
        corridor = _corridor_scan(360, half_width=2.0, length=8.0)
        for a, b in (
            (ring_close, ring_far),
            (ring_close, corridor),
            (ring_far, corridor),
        ):
            with self.subTest(a=a[:3], b=b[:3]):
                self.assertLess(
                    cosine_similarity(emb.embed(a), emb.embed(b)), 0.95
                )

    def test_empty_scan_returns_zero_vector(self) -> None:
        emb = ScanContextEmbedder(num_rings=8, num_sectors=8)
        v = emb.embed([])
        # _l2_normalize leaves an all-zero vector untouched (avoids NaN).
        self.assertEqual(v, [0.0] * 8)


if __name__ == "__main__":
    unittest.main()
