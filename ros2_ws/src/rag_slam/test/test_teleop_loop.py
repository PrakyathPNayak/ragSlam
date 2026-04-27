"""Tests for the teleop trajectory builder.

The builder is pure Python — no ROS, no time, no I/O — so it's directly
exercisable from the standard test runner.
"""

from __future__ import annotations

import math
import unittest

from rag_slam.scripts.teleop_loop import (
    Segment,
    build_segments,
    total_duration,
)


class BuildSegmentsTests(unittest.TestCase):
    def test_default_plan_has_eight_segments(self) -> None:
        # 4 sides × (straight + turn) = 8.
        segs = build_segments()
        self.assertEqual(len(segs), 8)
        # Alternating: even indices are straights, odd are turns.
        for i, seg in enumerate(segs):
            if i % 2 == 0:
                self.assertGreater(seg.linear, 0.0)
                self.assertEqual(seg.angular, 0.0)
            else:
                self.assertEqual(seg.linear, 0.0)
                self.assertGreater(seg.angular, 0.0)

    def test_durations_match_speeds(self) -> None:
        segs = build_segments(
            side_length=4.0, linear_speed=0.5, angular_speed=1.0, laps=1
        )
        # Straight: 4.0 m / 0.5 m/s = 8.0 s.
        self.assertAlmostEqual(segs[0].duration, 8.0, places=6)
        # Turn: pi/2 / 1.0 = pi/2 s.
        self.assertAlmostEqual(segs[1].duration, math.pi / 2.0, places=6)

    def test_multiple_laps_repeat(self) -> None:
        one_lap = build_segments(laps=1)
        three_laps = build_segments(laps=3)
        self.assertEqual(len(three_laps), 3 * len(one_lap))
        self.assertEqual(three_laps[: len(one_lap)], one_lap)

    def test_total_duration_sums_segments(self) -> None:
        segs = build_segments(
            side_length=2.0, linear_speed=1.0, angular_speed=2.0, laps=2
        )
        expected = 2 * 4 * (2.0 / 1.0 + (math.pi / 2.0) / 2.0)
        self.assertAlmostEqual(total_duration(segs), expected, places=6)

    def test_invalid_arguments_rejected(self) -> None:
        for kwargs in (
            {"side_length": 0.0},
            {"side_length": -1.0},
            {"linear_speed": 0.0},
            {"angular_speed": 0.0},
            {"laps": 0},
            {"laps": -2},
        ):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    build_segments(**kwargs)

    def test_segment_is_frozen(self) -> None:
        seg = Segment(linear=1.0, angular=0.0, duration=2.0)
        with self.assertRaises(Exception):
            seg.linear = 2.0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
