"""Unit tests for the pure-python helpers in :mod:`rag_slam.rag_slam_node`.

The ROS node module mostly defines ``main``/the node class lazily so
its top-level math helpers (``_wrap_angle``, ``_relative_pose_2d``,
``_invert_relative_pose_2d``) can be imported and tested without
``rclpy``. A bug in any of these silently corrupts every odometry
edge or every loop-closure measurement that flows through the node.
"""

from __future__ import annotations

import math
import unittest

from rag_slam.rag_slam_node import (
    _invert_relative_pose_2d,
    _relative_pose_2d,
    _wrap_angle,
)


def _pose_close(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    tol: float = 1e-9,
) -> bool:
    return (
        abs(a[0] - b[0]) <= tol
        and abs(a[1] - b[1]) <= tol
        and abs(_wrap_angle(a[2] - b[2])) <= tol
    )


class WrapAngleTests(unittest.TestCase):
    def test_within_range_unchanged(self) -> None:
        self.assertEqual(_wrap_angle(0.0), 0.0)
        self.assertAlmostEqual(_wrap_angle(1.0), 1.0)

    def test_above_pi(self) -> None:
        self.assertAlmostEqual(_wrap_angle(math.pi + 0.1), -math.pi + 0.1)

    def test_far_below_neg_pi(self) -> None:
        self.assertAlmostEqual(_wrap_angle(-3 * math.pi), math.pi)


class RelativePose2DTests(unittest.TestCase):
    def test_identity(self) -> None:
        rel = _relative_pose_2d((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.assertTrue(_pose_close(rel, (0.0, 0.0, 0.0)))

    def test_pure_translation_no_rotation(self) -> None:
        rel = _relative_pose_2d((0.0, 0.0, 0.0), (3.0, -1.0, 0.0))
        self.assertTrue(_pose_close(rel, (3.0, -1.0, 0.0)))

    def test_translation_in_rotated_frame(self) -> None:
        # A is at origin facing +y (yaw=pi/2). B is at (0, 5) world.
        # In A's frame, +x is world +y, so B should be at (5, 0).
        rel = _relative_pose_2d((0.0, 0.0, math.pi / 2), (0.0, 5.0, math.pi / 2))
        self.assertTrue(_pose_close(rel, (5.0, 0.0, 0.0)))

    def test_yaw_difference_wrapped(self) -> None:
        rel = _relative_pose_2d((0.0, 0.0, 3.0), (0.0, 0.0, -3.0))
        self.assertAlmostEqual(rel[0], 0.0)
        self.assertAlmostEqual(rel[1], 0.0)
        # 3 → -3 raw diff is -6 which wraps to +2π−6 ≈ 0.2832.
        self.assertAlmostEqual(rel[2], _wrap_angle(-6.0))


class InvertRelativePose2DTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        # Inverting twice must return the original.
        rel = (1.5, -2.0, 0.7)
        twice = _invert_relative_pose_2d(_invert_relative_pose_2d(rel))
        self.assertTrue(_pose_close(rel, twice))

    def test_compose_with_relative_yields_identity(self) -> None:
        # If b_in_a = relative(a, b), then a_in_b = invert(b_in_a) and
        # composing them must place a back at origin in a's own frame.
        a = (2.0, -3.0, 0.4)
        b = (5.0, 1.0, -1.1)
        b_in_a = _relative_pose_2d(a, b)
        a_in_b = _invert_relative_pose_2d(b_in_a)
        # a in b's frame, then b in a's frame: chain to a in a's frame.
        # Compose: (b_in_a) ∘ (a_in_b) should be identity.
        cx = (
            math.cos(b_in_a[2]) * a_in_b[0]
            - math.sin(b_in_a[2]) * a_in_b[1]
            + b_in_a[0]
        )
        cy = (
            math.sin(b_in_a[2]) * a_in_b[0]
            + math.cos(b_in_a[2]) * a_in_b[1]
            + b_in_a[1]
        )
        cyaw = _wrap_angle(b_in_a[2] + a_in_b[2])
        self.assertAlmostEqual(cx, 0.0, places=9)
        self.assertAlmostEqual(cy, 0.0, places=9)
        self.assertAlmostEqual(cyaw, 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
