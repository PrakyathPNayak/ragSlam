"""Launch ragSlam against a Gazebo simulation.

This launch file is the smoke-test entry point introduced in loop 3,
migrated to ROS 2 Jazzy / Gazebo Harmonic. It brings up a Gazebo world
with four visually-distinct landmarks arranged in a rectangular loop
and runs ``rag_slam_node`` configured for the demo.

Why everything is wrapped in a function: the file is parsed by
``launch_testing`` at import time, including in environments where ROS
is not available. The ROS imports therefore stay inside
:func:`generate_launch_description` so the **structural** test
(``test/test_launch_file.py``) can verify the file is syntactically
valid without requiring ``rclpy``/``launch`` to be installed.

Migration notes (Humble → Jazzy)
--------------------------------

* ROS 2 Jazzy ships with **Gazebo Harmonic** (a.k.a. Modern Gazebo /
  ``gz-sim``); ``gazebo_ros`` (Gazebo Classic) is no longer
  supported.  The demo therefore uses ``ros_gz_sim``'s
  ``gz_sim.launch.py`` and passes the world via ``gz_args`` rather
  than the legacy ``world`` argument.
* Modern Gazebo does not publish ``/clock`` / ``/cmd_vel`` /
  ``/odom`` / ``/scan`` directly — those names are bridged from
  ``gz`` topics by ``ros_gz_bridge``'s ``parameter_bridge``. We start
  one for the topics the rag_slam_node and the teleop driver expect.
* World files now use the ``.sdf`` extension (the ``.world`` extension
  was a Classic convention).
"""

from __future__ import annotations

import os


# Pure helpers — exposed at module scope so unit tests can poke at them
# without invoking the full launch system.

DEFAULT_WORLD_RELATIVE = os.path.join("gazebo", "worlds", "empty_room.sdf")
DEFAULT_RVIZ_RELATIVE = os.path.join("rviz", "rag_slam.rviz")
DEFAULT_WORLD_NAME = "empty_room.sdf"


def _resolve_world_path(package_share: str, world_arg: str | None) -> str:
    """Resolve the world file path.

    If ``world_arg`` is set and absolute, use it as-is. Otherwise look
    inside the installed package share directory under
    ``gazebo/worlds/``. Returning the input unchanged when it is not a
    file is intentional — Gazebo will surface a clear error.
    """

    if world_arg and os.path.isabs(world_arg):
        return world_arg
    name = world_arg or DEFAULT_WORLD_NAME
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
        OpaqueFunction,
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
        "world", default_value=DEFAULT_WORLD_NAME,
        description="World file name under gazebo/worlds/, "
                    "or an absolute path.")
    rviz_arg = DeclareLaunchArgument(
        "rviz", default_value="true",
        description="Launch RViz with the demo config.")
    teleop_arg = DeclareLaunchArgument(
        "teleop", default_value="true",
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

    # ----- Gazebo (Harmonic) -----
    #
    # ``ros_gz_sim``'s ``gz_sim.launch.py`` accepts a single ``gz_args``
    # string (the args you'd pass to the ``gz sim`` CLI). We resolve
    # the world path through :func:`_resolve_world_path` at runtime via
    # an ``OpaqueFunction`` so the user can pass either a bare name
    # (``empty_room.sdf``) or an absolute path (``/tmp/my.sdf``).

    def _launch_gazebo(context):
        world_value = world_cfg.perform(context)
        resolved = _resolve_world_path(pkg_share, world_value)
        # ``-r`` runs the simulation immediately; ``-v 4`` is verbose
        # enough to surface plugin-load failures in CI without being
        # firehose-noisy.
        gz_args = f"-r -v 4 {resolved}"
        return [IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                PathJoinSubstitution([
                    FindPackageShare("ros_gz_sim"),
                    "launch", "gz_sim.launch.py",
                ]),
            ]),
            launch_arguments={"gz_args": gz_args}.items(),
        )]

    gazebo = OpaqueFunction(function=_launch_gazebo)

    # ----- ROS ↔ gz topic bridge -----
    #
    # The rag_slam_node subscribes to ``/scan`` and ``/odom`` and the
    # teleop driver publishes ``/cmd_vel``. Modern Gazebo exposes those
    # on its own transport, so we bridge them through ``parameter_bridge``.
    # ``/clock`` is bridged so ``use_sim_time:=true`` actually advances.
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="rag_slam_gz_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
            "/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model",
        ],
        parameters=[{"use_sim_time": use_sim_time}],
        output="screen",
    )

    # Static map → odom transform so RViz with Fixed Frame=map can
    # render the odom-frame TF chain (base_link, lidar, etc.) and the
    # /rag_slam/optimised_path that is published in the map frame.
    # The demo doesn't run a separate localizer, so map and odom are
    # treated as coincident at startup.
    map_to_odom = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="rag_slam_map_to_odom",
        arguments=["0", "0", "0", "0", "0", "0", "map", "odom"],
        parameters=[{"use_sim_time": use_sim_time}],
        output="screen",
    )

    rag_slam_node = Node(
        package="rag_slam",
        executable="rag_slam_node",
        name="rag_slam_node",
        output="screen",
        parameters=[{
            "use_sim_time": use_sim_time,
            "submap_min_travel_distance": 1.0,
            "loop_closure_top_k": 8,
            "loop_closure_recent_window": 3,
            "loop_closure_max_pose_distance": 5.0,
            "loop_closure_min_score": 0.78,
            "embedder_type": embedder_cfg,
        }],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", os.path.join(pkg_share, "rviz", "rag_slam.rviz")],
        parameters=[{"use_sim_time": use_sim_time}],
        condition=IfCondition(rviz_cfg),
    )

    teleop_proc = ExecuteProcess(
        cmd=[
            "ros2", "run", "rag_slam", "rag_slam_teleop_loop",
            "--side-length", "3.0",
            "--linear-speed", "0.4",
            "--angular-speed", "0.7",
            "--laps", "2",
        ],
        condition=IfCondition(teleop_cfg),
        output="screen",
    )

    return LaunchDescription([
        use_sim_time_arg, world_arg, rviz_arg, teleop_arg, embedder_arg,
        gazebo, bridge, map_to_odom, rag_slam_node, rviz_node, teleop_proc,
    ])
