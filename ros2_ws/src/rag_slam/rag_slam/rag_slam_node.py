"""ROS 2 entry point.

Importing this module without ``rclpy`` installed raises ``ImportError``
at call time of :func:`main` rather than at import time, so the rest of
the ``rag_slam`` package remains importable in plain-Python environments
(unit tests, notebooks, CI without ROS).
"""

from __future__ import annotations

import math

from rag_slam.embeddings import Embedder, HashProjectionEmbedder
from rag_slam.embedders import ScanContextEmbedder
from rag_slam.loop_closure import LoopClosureConfig, LoopClosureDetector
from rag_slam.map_ingestor import MapIngestor
from rag_slam.query_engine import QueryEngine
from rag_slam.rag_store import InMemoryRagStore


def _build_embedder(name: str) -> Embedder:
    """Factory used by both the ROS node and unit tests.

    Centralising the dispatch here keeps the ROS node thin and gives us
    a single place to test the parameter wiring without spinning up
    rclpy. ``name`` matches a (case-insensitive) embedder kind:

    * ``"hash"`` — the loop-1 default, kept for backward compatibility.
    * ``"scan_context"`` — loop-4 rotation-invariant geometric embedder.

    Unknown names raise :class:`ValueError`. We do this rather than
    silently falling back so a typo in a launch file becomes a loud
    startup failure.
    """
    key = name.strip().lower()
    if key in ("hash", "hash_projection", "hashprojection"):
        return HashProjectionEmbedder(dim=64)
    if key in ("scan_context", "scancontext", "sc"):
        return ScanContextEmbedder()
    raise ValueError(
        f"unknown embedder_type {name!r}; "
        f"expected one of: 'hash', 'scan_context'"
    )


def main(args: list[str] | None = None) -> None:
    """Spin the ragSlam ROS 2 node.

    Loop 2 wiring:

    * ``/odom`` → cached pose.
    * ``/scan`` → fed through :class:`MapIngestor.maybe_emit_submap`
      (distance-triggered) and, when a submap fires, into
      :class:`LoopClosureDetector.ingest_submap` (which both inserts the
      submap into the RAG store *and* asks the store whether the
      observation closes a loop).
    * Detected closures are published as ``geometry_msgs/PoseStamped`` on
      ``/rag_slam/loop_closures`` with the *relative* pose in the
      ``rag_slam/query`` frame. A custom message with both ids is
      deferred to a future loop.
    * ``/rag_slam/dump_size`` (``std_srvs/Trigger``) reports store size —
      smoke-test hook for end-to-end wiring.
    """

    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import LaserScan
        from nav_msgs.msg import Odometry
        from geometry_msgs.msg import PoseStamped
        from std_srvs.srv import Trigger
    except ImportError as exc:  # pragma: no cover - exercised only without ROS
        raise ImportError(
            "rag_slam_node requires ROS 2 (rclpy + sensor_msgs + nav_msgs + "
            "geometry_msgs + std_srvs). Source your ROS 2 workspace before "
            "running."
        ) from exc

    class RagSlamNode(Node):
        def __init__(self) -> None:
            super().__init__("rag_slam_node")

            # Parameters (declared so they can be tuned via launch / CLI).
            self.declare_parameter("submap_min_travel_distance", 1.0)
            self.declare_parameter("loop_closure_top_k", 5)
            self.declare_parameter("loop_closure_recent_window", 5)
            self.declare_parameter("loop_closure_max_pose_distance", 5.0)
            self.declare_parameter("loop_closure_min_score", 0.85)
            self.declare_parameter("embedder_type", "scan_context")

            min_travel = float(
                self.get_parameter("submap_min_travel_distance").value
            )
            cfg = LoopClosureConfig(
                top_k=int(self.get_parameter("loop_closure_top_k").value),
                recent_window=int(
                    self.get_parameter("loop_closure_recent_window").value
                ),
                max_pose_distance=float(
                    self.get_parameter("loop_closure_max_pose_distance").value
                ),
                min_score=float(
                    self.get_parameter("loop_closure_min_score").value
                ),
            )

            self._embedder = _build_embedder(
                str(self.get_parameter("embedder_type").value)
            )
            self._store = InMemoryRagStore()
            self._ingestor = MapIngestor(
                self._embedder, self._store, min_travel_distance=min_travel
            )
            self._query_engine = QueryEngine(self._embedder, self._store)
            self._detector = LoopClosureDetector(
                self._embedder, self._store, cfg
            )

            self._last_pose: tuple[float, float, float] | None = None

            self.create_subscription(Odometry, "/odom", self._on_odom, 10)
            self.create_subscription(LaserScan, "/scan", self._on_scan, 10)
            self.create_service(Trigger, "/rag_slam/dump_size", self._on_dump_size)
            self._closure_pub = self.create_publisher(
                PoseStamped, "/rag_slam/loop_closures", 10
            )

            self.get_logger().info(
                f"rag_slam_node up — embedder={type(self._embedder).__name__}"
                f"(dim={self._embedder.dim}), "
                f"store=InMemoryRagStore, "
                f"submap_min_travel_distance={min_travel:.2f}m, "
                f"loop_closure={cfg}"
            )

        # Callback ``msg`` parameters are intentionally untyped: typing
        # them would require importing nav_msgs/sensor_msgs at module
        # load time, which breaks ``import rag_slam.rag_slam_node`` in
        # plain-Python environments (unit tests, CI without ROS).

        def _on_odom(self, msg) -> None:  # nav_msgs/Odometry
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            # Yaw from quaternion (planar approx).
            siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            yaw = math.atan2(siny_cosp, cosy_cosp)
            self._last_pose = (p.x, p.y, yaw)

        def _on_scan(self, msg) -> None:  # sensor_msgs/LaserScan
            if self._last_pose is None:
                # No odometry yet — without a pose we cannot run the
                # geometric filter, so wait.
                return
            ranges = [
                r if r == r and r != float("inf") else 0.0 for r in msg.ranges
            ]
            ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            submap = self._ingestor.maybe_emit_submap(
                ranges, pose=self._last_pose, timestamp=ts
            )
            if submap is None:
                return

            sid, candidate = self._detector.ingest_submap(submap)
            if candidate is None:
                return

            self.get_logger().info(
                f"loop closure: query={candidate.query_id} match={candidate.match_id} "
                f"score={candidate.score:.3f} rel_pose={candidate.rel_pose}"
            )

            pose_msg = PoseStamped()
            pose_msg.header.stamp = msg.header.stamp
            # The published pose lives in the query submap's local frame;
            # downstream consumers can fuse it with the stored query pose
            # (looked up by id) to recover a world-frame correction.
            pose_msg.header.frame_id = f"rag_slam/submap_{sid}"
            rdx, rdy, rdyaw = candidate.rel_pose
            pose_msg.pose.position.x = rdx
            pose_msg.pose.position.y = rdy
            pose_msg.pose.position.z = 0.0
            # Yaw → quaternion (z-axis only).
            pose_msg.pose.orientation.z = math.sin(rdyaw / 2.0)
            pose_msg.pose.orientation.w = math.cos(rdyaw / 2.0)
            self._closure_pub.publish(pose_msg)

        def _on_dump_size(self, _request, response):  # std_srvs/Trigger
            response.success = True
            response.message = f"rag_store_size={len(self._store)}"
            return response

    rclpy.init(args=args)
    node = RagSlamNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
