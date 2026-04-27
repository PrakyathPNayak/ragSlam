"""Launch ragSlam against a Gazebo simulation.

This launch file is the smoke-test entry point introduced in loop 3. It
brings up a Gazebo world with four visually-distinct landmarks arranged
in a rectangular loop, spawns a small differential-drive robot
(``turtlebot3_burger`` by default), and runs ``rag_slam_node``
configured for the demo.

Why everything is wrapped in a function: the file is parsed by
``launch_testing`` at import time, including in environments where ROS
is not available. The ``ros2_ws`` ROS imports therefore stay inside
:func:`generate_launch_description` so the **structural** test
(``test/test_launch_file.py``) can verify the file is syntactically
valid without requiring ``rclpy``/``launch`` to be installed.
"""

from __future__ import annotations

import os


# Pure helpers — exposed at module scope so unit tests can poke at them
# without invoking the full launch system.

DEFAULT_WORLD_RELATIVE = os.path.join("gazebo", "worlds", "empty_room.world")
DEFAULT_RVIZ_RELATIVE = os.path.join("rviz", "rag_slam.rviz")


def _resolve_world_path(package_share: str, world_arg: str | None) -> str:
    """Resolve the world file path.

    If ``world_arg`` is set and absolute, use it as-is. Otherwise look
    inside the installed package share directory under
    ``gazebo/worlds/``. Returning the input unchanged when it is not a
    file is intentional — Gazebo will surface a clear error.
    """

    if world_arg and os.path.isabs(world_arg):
        return world_arg
    name = world_arg or "empty_room.world"
    return os.path.join(package_share, "gazebo", "worlds", name)


def generate_launch_description():  # pragma: no cover - exercised only with ROS
    """Build the launch description.

    Imports of ``launch`` / ``launch_ros`` happen inside the function so
    the module can be imported without ROS installed (used by the
    structural test).
    """
    from ament_index_python.packages import get_package_share_directory
    from launch import LaunchDescription
    from launch.actions import (
        DeclareLaunchArgument,
        ExecuteProcess,
        IncludeLaunchDescription,
    )
    from launch.conditions import IfCondition
    from launch.launch_description_sources import PythonLaunchDescriptionSource
    from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
    from launch_ros.actions import Node
    from launch_ros.substitutions import FindPackageShare

    pkg_share = get_package_share_directory("rag_slam")

    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time", default_value="true",
        description="Use Gazebo /clock as the time source.")
    world_arg = DeclareLaunchArgument(
        "world", default_value="empty_room.world",
        description="World file name under gazebo/worlds/, "
                    "or an absolute path.")
    rviz_arg = DeclareLaunchArgument(
        "rviz", default_value="false",
        description="Launch RViz with the demo config.")
    teleop_arg = DeclareLaunchArgument(
        "teleop", default_value="false",
        description="Run scripts/teleop_loop.py to drive the rectangle.")
    embedder_arg = DeclareLaunchArgument(
        "embedder_type", default_value="scan_context",
        description="Which Embedder to instantiate. "
                    "'hash' = bootstrap HashProjectionEmbedder; "
                    "'scan_context' = rotation-invariant geometric "
                    "embedder (loop-4 default).")

    use_sim_time = LaunchConfiguration("use_sim_time")
    world_cfg = LaunchConfiguration("world")
    rviz_cfg = LaunchConfiguration("rviz")
    teleop_cfg = LaunchConfiguration("teleop")
    embedder_cfg = LaunchConfiguration("embedder_type")

    # Gazebo with the demo world. We use gazebo_ros' canned launch file
    # so this works against either Gazebo Classic (Humble) or modern
    # gz-sim if the user has the corresponding bridge installed.
    world_path = PathJoinSubstitution(
        [FindPackageShare("rag_slam"), "gazebo", "worlds", world_cfg]
    )
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare("gazebo_ros"),
                                  "launch", "gazebo.launch.py"]),
        ]),
        launch_arguments={"world": world_path}.items(),
    )

    rag_slam_node = Node(
        package="rag_slam",
        executable="rag_slam_node",
        name="rag_slam_node",
        output="screen",
        parameters=[{
            "use_sim_time": use_sim_time,
            "submap_min_travel_distance": 1.0,
            "loop_closure_top_k": 5,
            "loop_closure_recent_window": 5,
            "loop_closure_max_pose_distance": 5.0,
            "loop_closure_min_score": 0.85,
            "embedder_type": embedder_cfg,
        }],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", os.path.join(pkg_share, "rviz", "rag_slam.rviz")],
        condition=IfCondition(rviz_cfg),
    )

    teleop_proc = ExecuteProcess(
        cmd=["ros2", "run", "rag_slam", "rag_slam_teleop_loop"],
        condition=IfCondition(teleop_cfg),
        output="screen",
    )

    return LaunchDescription([
        use_sim_time_arg, world_arg, rviz_arg, teleop_arg, embedder_arg,
        gazebo, rag_slam_node, rviz_node, teleop_proc,
    ])
