"""Structural test for the demo launch file.

We deliberately do **not** call ``generate_launch_description`` here —
that requires ``launch`` / ``launch_ros`` / ``ament_index_python``,
which we do not want to make hard test dependencies. Instead we:

* import the launch module as plain Python (no ROS imports happen at
  module scope, by construction);
* assert it exposes ``generate_launch_description``;
* exercise the pure helper :func:`_resolve_world_path` so a regression
  in path-handling logic shows up here, not at runtime in Gazebo.

The full launch is exercised by the opt-in integration test
(``test_integration_ros.py``) when the env var
``RAG_SLAM_ENABLE_ROS_TESTS=1`` is set.
"""

from __future__ import annotations

import importlib.util
import os
import unittest


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_LAUNCH_FILE = os.path.join(
    _REPO_ROOT, "ros2_ws", "src", "rag_slam", "launch", "rag_slam_demo.launch.py"
)


def _load_launch_module():
    spec = importlib.util.spec_from_file_location(
        "rag_slam_demo_launch", _LAUNCH_FILE
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LaunchFileStructureTests(unittest.TestCase):
    def test_launch_file_exists(self) -> None:
        self.assertTrue(
            os.path.isfile(_LAUNCH_FILE),
            msg=f"missing launch file: {_LAUNCH_FILE}",
        )

    def test_module_imports_without_ros(self) -> None:
        module = _load_launch_module()
        self.assertTrue(hasattr(module, "generate_launch_description"))
        self.assertTrue(callable(module.generate_launch_description))

    def test_resolve_world_path_uses_share_for_relative_names(self) -> None:
        module = _load_launch_module()
        share = "/opt/ros/jazzy/share/rag_slam"
        resolved = module._resolve_world_path(share, "empty_room.sdf")
        self.assertEqual(
            resolved,
            os.path.join(share, "gazebo", "worlds", "empty_room.sdf"),
        )

    def test_resolve_world_path_passes_absolute_through(self) -> None:
        module = _load_launch_module()
        abs_path = "/tmp/elsewhere/my.sdf"
        self.assertEqual(
            module._resolve_world_path("/opt/share", abs_path),
            abs_path,
        )

    def test_resolve_world_path_default(self) -> None:
        module = _load_launch_module()
        share = "/opt/share"
        self.assertEqual(
            module._resolve_world_path(share, None),
            os.path.join(share, "gazebo", "worlds", "empty_room.sdf"),
        )


class WorldFileTests(unittest.TestCase):
    """The world is XML; we only assert it parses and contains the
    landmarks the loop-closure demo expects."""

    def test_world_has_four_distinct_landmarks(self) -> None:
        import xml.etree.ElementTree as ET

        world_file = os.path.join(
            _REPO_ROOT, "gazebo", "worlds", "empty_room.sdf"
        )
        tree = ET.parse(world_file)
        # Find every <model> element with a name starting with "landmark_".
        landmarks = [
            m for m in tree.iter("model")
            if (m.get("name") or "").startswith("landmark_")
        ]
        self.assertGreaterEqual(
            len(landmarks), 4,
            msg=f"expected >=4 landmarks, got {len(landmarks)}",
        )
        names = {m.get("name") for m in landmarks}
        # Names must be unique so visual descriptors differ.
        self.assertEqual(len(names), len(landmarks))

    def test_world_enables_modern_gazebo_systems(self) -> None:
        """ROS 2 Jazzy uses Gazebo Harmonic, which (unlike Classic) does
        not enable physics, scene-broadcaster, user-commands or sensors
        implicitly. A regression that drops any of those plugin entries
        would silently break the simulation, so we pin them here."""
        import xml.etree.ElementTree as ET

        world_file = os.path.join(
            _REPO_ROOT, "gazebo", "worlds", "empty_room.sdf"
        )
        tree = ET.parse(world_file)
        plugin_names = {
            (p.get("name") or "") for p in tree.iter("plugin")
        }
        for required in (
            "gz::sim::systems::Physics",
            "gz::sim::systems::SceneBroadcaster",
            "gz::sim::systems::UserCommands",
            "gz::sim::systems::Sensors",
        ):
            self.assertIn(
                required, plugin_names,
                msg=f"world is missing required gz-sim plugin {required!r}",
            )


if __name__ == "__main__":
    unittest.main()
