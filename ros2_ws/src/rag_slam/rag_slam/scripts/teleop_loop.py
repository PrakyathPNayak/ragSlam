"""Non-interactive teleop driver.

Drives a differential-drive robot around a rectangle by publishing
``geometry_msgs/Twist`` to ``/cmd_vel``. Used by the loop 3 smoke test
to walk the demo world.

Like :mod:`rag_slam.rag_slam_node`, this module imports ROS bindings
*inside* :func:`main` so the file remains importable in plain-Python
environments. The trajectory itself — :func:`build_segments` — is pure
Python and unit-tested.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Segment:
    """One leg of a piecewise-constant cmd_vel plan.

    ``linear`` is forward velocity in m/s, ``angular`` is yaw rate in
    rad/s, and ``duration`` is how long to publish that command (s).
    """

    linear: float
    angular: float
    duration: float


def build_segments(
    side_length: float = 4.0,
    linear_speed: float = 0.2,
    angular_speed: float = 0.5,
    laps: int = 1,
) -> list[Segment]:
    """Return a sequence of segments that walks an axis-aligned rectangle.

    The plan alternates straight + turn segments, returning to (close
    to) the start after ``laps`` complete circuits. Durations are
    derived from the requested side length and the linear / angular
    speeds, so the same plan adapts to slower or faster robots.

    Raises
    ------
    ValueError
        If any of ``side_length``, ``linear_speed``, ``angular_speed``,
        ``laps`` are non-positive (the trajectory would be ill-defined).
    """

    if side_length <= 0.0:
        raise ValueError("side_length must be positive")
    if linear_speed <= 0.0:
        raise ValueError("linear_speed must be positive")
    if angular_speed <= 0.0:
        raise ValueError("angular_speed must be positive")
    if laps <= 0:
        raise ValueError("laps must be positive")

    straight_dt = side_length / linear_speed
    turn_dt = (math.pi / 2.0) / angular_speed
    one_side: list[Segment] = [
        Segment(linear=linear_speed, angular=0.0, duration=straight_dt),
        Segment(linear=0.0, angular=angular_speed, duration=turn_dt),
    ]
    return one_side * (4 * laps)


def total_duration(segments: Iterable[Segment]) -> float:
    """Wall-clock time required to execute ``segments``."""
    return sum(s.duration for s in segments)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - ROS only
    """Publish the rectangle plan on ``/cmd_vel`` and exit."""

    import argparse
    import time

    parser = argparse.ArgumentParser(description="ragSlam loop teleop driver")
    parser.add_argument("--side-length", type=float, default=4.0)
    parser.add_argument("--linear-speed", type=float, default=0.2)
    parser.add_argument("--angular-speed", type=float, default=0.5)
    parser.add_argument("--laps", type=int, default=1)
    parser.add_argument("--rate-hz", type=float, default=10.0)
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        import rclpy
        from rclpy.node import Node
        from geometry_msgs.msg import Twist
    except ImportError as exc:
        raise ImportError(
            "teleop_loop requires ROS 2 (rclpy + geometry_msgs). "
            "Source your ROS 2 workspace before running."
        ) from exc

    segments = build_segments(
        side_length=args.side_length,
        linear_speed=args.linear_speed,
        angular_speed=args.angular_speed,
        laps=args.laps,
    )

    rclpy.init()
    node = Node("rag_slam_teleop_loop")
    pub = node.create_publisher(Twist, "/cmd_vel", 10)
    period = 1.0 / max(args.rate_hz, 1.0)
    try:
        for seg in segments:
            msg = Twist()
            msg.linear.x = seg.linear
            msg.angular.z = seg.angular
            t_end = time.monotonic() + seg.duration
            while time.monotonic() < t_end and rclpy.ok():
                pub.publish(msg)
                time.sleep(period)
        # Stop the robot cleanly.
        pub.publish(Twist())
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
