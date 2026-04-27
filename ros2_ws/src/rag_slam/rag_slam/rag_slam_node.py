"""ROS 2 entry point.

Importing this module without ``rclpy`` installed raises ``ImportError``
at call time of :func:`main` rather than at import time, so the rest of
the ``rag_slam`` package remains importable in plain-Python environments
(unit tests, notebooks, CI without ROS).
"""

from __future__ import annotations

import math

from rag_slam.embeddings import HashProjectionEmbedder
from rag_slam.map_ingestor import MapIngestor
from rag_slam.query_engine import QueryEngine
from rag_slam.rag_store import InMemoryRagStore


def main(args: list[str] | None = None) -> None:
    """Spin the ragSlam ROS 2 node.

    The node is intentionally minimal in loop 1: it instantiates the
    embedder + store + ingestor + query engine, subscribes to ``/scan``
    and ``/odom``, and ingests every laser scan as a memory entry. A
    ``Trigger`` service on ``/rag_slam/dump_size`` reports the current
    store size — a smoke-test hook for end-to-end wiring.
    """

    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import LaserScan
        from nav_msgs.msg import Odometry
        from std_srvs.srv import Trigger
    except ImportError as exc:  # pragma: no cover - exercised only without ROS
        raise ImportError(
            "rag_slam_node requires ROS 2 (rclpy + sensor_msgs + nav_msgs + "
            "std_srvs). Source your ROS 2 workspace before running."
        ) from exc

    class RagSlamNode(Node):
        def __init__(self) -> None:
            super().__init__("rag_slam_node")
            self._embedder = HashProjectionEmbedder(dim=64)
            self._store = InMemoryRagStore()
            self._ingestor = MapIngestor(self._embedder, self._store)
            self._query_engine = QueryEngine(self._embedder, self._store)

            self._last_pose: tuple[float, float, float] | None = None

            self.create_subscription(Odometry, "/odom", self._on_odom, 10)
            self.create_subscription(LaserScan, "/scan", self._on_scan, 10)
            self.create_service(Trigger, "/rag_slam/dump_size", self._on_dump_size)

            self.get_logger().info(
                "rag_slam_node up — embedder=HashProjection(dim=64), "
                "store=InMemoryRagStore"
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
            ranges = [r if r == r and r != float("inf") else 0.0 for r in msg.ranges]
            ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self._ingestor.ingest(ranges, pose=self._last_pose, timestamp=ts)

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
