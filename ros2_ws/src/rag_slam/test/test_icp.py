"""Tests for the 2-D ICP geometric verifier."""

from __future__ import annotations

import math
import unittest

from rag_slam.icp import IcpResult, icp_2d, scan_to_points


def _square(cx: float = 0.0, cy: float = 0.0, side: float = 4.0, n: int = 40):
    pts = []
    s = side / 2.0
    step = side / n
    for i in range(n):
        t = -s + i * step
        pts.append((cx - s, cy + t))
        pts.append((cx + s, cy + t))
        pts.append((cx + t, cy - s))
        pts.append((cx + t, cy + s))
    return pts


def _transform(points, dx: float, dy: float, dyaw: float):
    c, s = math.cos(dyaw), math.sin(dyaw)
    return [(c * x - s * y + dx, s * x + c * y + dy) for x, y in points]


class IcpTests(unittest.TestCase):
    def test_identity_recovers_zero_pose(self) -> None:
        cloud = _square()
        out = icp_2d(cloud, cloud)
        self.assertLess(out.residual, 1e-6)
        self.assertGreater(out.inlier_ratio, 0.99)
        for v in out.rel_pose:
            self.assertAlmostEqual(v, 0.0, places=4)

    def test_recovers_known_translation(self) -> None:
        cloud = _square()
        moved = _transform(cloud, 0.3, -0.4, 0.0)
        out = icp_2d(cloud, moved, max_correspondence_distance=2.0)
        self.assertAlmostEqual(out.rel_pose[0], 0.3, places=2)
        self.assertAlmostEqual(out.rel_pose[1], -0.4, places=2)
        self.assertAlmostEqual(out.rel_pose[2], 0.0, places=2)
        self.assertLess(out.residual, 1e-3)

    def test_recovers_known_rotation(self) -> None:
        # Use an asymmetric L-shape so ICP can't slide along a
        # symmetry axis and converge to the wrong answer.
        cloud = []
        for i in range(40):
            cloud.append((i * 0.1, 0.0))
            cloud.append((0.0, i * 0.1))
        moved = _transform(cloud, 0.1, -0.05, 0.4)
        out = icp_2d(
            cloud,
            moved,
            initial_guess=(0.05, -0.02, 0.35),
            max_correspondence_distance=2.0,
            max_iter=80,
        )
        self.assertAlmostEqual(out.rel_pose[2], 0.4, places=2)
        self.assertLess(out.residual, 5e-3)

    def test_rejects_disjoint_clouds(self) -> None:
        a = _square(cx=0.0, cy=0.0)
        b = _square(cx=20.0, cy=20.0)
        out = icp_2d(a, b, max_correspondence_distance=0.3)
        self.assertEqual(out.inlier_ratio, 0.0)
        self.assertEqual(out.residual, float("inf"))

    def test_empty_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            icp_2d([], [(0.0, 0.0)])
        with self.assertRaises(ValueError):
            icp_2d([(0.0, 0.0)], [])

    def test_scan_to_points_filters_inf_and_range(self) -> None:
        ranges = [1.0, float("inf"), float("nan"), 0.05, 50.0, 2.0]
        pts = scan_to_points(
            ranges,
            angle_min=0.0,
            angle_increment=math.pi / 6,
            range_min=0.1,
            range_max=10.0,
        )
        # Only indices 0 (1.0) and 5 (2.0) survive.
        self.assertEqual(len(pts), 2)


if __name__ == "__main__":
    unittest.main()
