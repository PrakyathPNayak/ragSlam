"""Opt-in integration test: drive the demo launch and look for closures.

This test is **gated** by the environment variable
``RAG_SLAM_ENABLE_ROS_TESTS=1`` and skipped otherwise. It also skips
gracefully if any of ``rclpy`` / ``launch`` / ``launch_testing`` /
``geometry_msgs`` aren't importable, so the rest of the unit-test suite
stays runnable in plain-Python environments (notebooks, CI without ROS,
contributor laptops).

What it asserts when it runs
----------------------------

1. ``rag_slam_demo.launch.py`` produces a ``LaunchDescription`` whose
   set of declared launch arguments matches the public contract
   (``use_sim_time``, ``world``, ``rviz``, ``teleop``).

That is intentionally a *low* bar: a real end-to-end test requires
Gazebo + a real robot model, which we cannot guarantee in CI. Loop 4 is
expected to extend this with a ``launch_testing`` harness that runs the
node for ~30 s and asserts at least one ``geometry_msgs/PoseStamped``
arrives on ``/rag_slam/loop_closures``.
"""

from __future__ import annotations

import os
import unittest


_GATE = os.environ.get("RAG_SLAM_ENABLE_ROS_TESTS") == "1"


@unittest.skipUnless(_GATE, "RAG_SLAM_ENABLE_ROS_TESTS != 1; skipping ROS test")
class RosLaunchSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            # We only need the ``launch`` family; ``rclpy`` is not used
            # in this lightweight check but its absence is a strong
            # signal that the ROS environment isn't sourced.
            import launch  # noqa: F401
            import launch_ros  # noqa: F401
            import ament_index_python  # noqa: F401
        except ImportError as exc:  # pragma: no cover - env-dependent
            self.skipTest(f"ROS launch tooling unavailable: {exc}")

    def test_launch_description_has_expected_arguments(self) -> None:
        import importlib.util

        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
        )
        launch_file = os.path.join(
            repo_root, "ros2_ws", "src", "rag_slam", "launch",
            "rag_slam_demo.launch.py",
        )
        spec = importlib.util.spec_from_file_location(
            "rag_slam_demo_launch", launch_file
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        ld = module.generate_launch_description()
        from launch.actions import DeclareLaunchArgument
        declared_args = {
            a.name: a for a in ld.entities
            if isinstance(a, DeclareLaunchArgument)
        }
        self.assertEqual(
            set(declared_args),
            {"use_sim_time", "world", "rviz", "teleop", "embedder_type"},
        )
        # Pin the default — accidentally flipping it back to "hash" would
        # silently regress the loop-4 demo.
        self.assertEqual(
            declared_args["embedder_type"].default_value[0].text,
            "scan_context",
        )


if __name__ == "__main__":
    unittest.main()
