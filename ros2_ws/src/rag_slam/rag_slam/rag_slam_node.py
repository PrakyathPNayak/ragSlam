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
from rag_slam.pose_graph import PoseGraph2D
from rag_slam.query_engine import QueryEngine
from rag_slam.rag_store import InMemoryRagStore


def _build_embedder(
    name: str,
    *,
    max_range: float = 80.0,
    feature_mode: str = "ringkey",
) -> Embedder:
    """Factory used by both the ROS node and unit tests.

    Centralising the dispatch here keeps the ROS node thin and gives us
    a single place to test the parameter wiring without spinning up
    rclpy. ``name`` matches a (case-insensitive) embedder kind:

    * ``"hash"`` — the loop-1 default, kept for backward compatibility.
    * ``"scan_context"`` — loop-4 rotation-invariant geometric embedder.
      ``max_range`` and ``feature_mode`` are forwarded; both are ignored
      for the hash embedder.

    Unknown names raise :class:`ValueError`. We do this rather than
    silently falling back so a typo in a launch file becomes a loud
    startup failure.
    """
    key = name.strip().lower()
    if key in ("hash", "hash_projection", "hashprojection"):
        return HashProjectionEmbedder(dim=64)
    if key in ("scan_context", "scancontext", "sc"):
        return ScanContextEmbedder(
            max_range=max_range, feature_mode=feature_mode
        )
    raise ValueError(
        f"unknown embedder_type {name!r}; "
        f"expected one of: 'hash', 'scan_context'"
    )


def _wrap_angle(a: float) -> float:
    """Wrap an angle to ``(-π, π]`` (mirrors :mod:`rag_slam.pose_graph`)."""
    while a > math.pi:
        a -= 2.0 * math.pi
    while a <= -math.pi:
        a += 2.0 * math.pi
    return a


def _relative_pose_2d(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Pose ``b`` expressed in ``a``'s frame, as ``(dx, dy, dyaw)``.

    Used by the ROS node to convert two world-frame submap poses into
    the relative measurement that the pose graph wants on its
    odometry edges.
    """
    dx_w = b[0] - a[0]
    dy_w = b[1] - a[1]
    c = math.cos(a[2])
    s = math.sin(a[2])
    return (
        c * dx_w + s * dy_w,
        -s * dx_w + c * dy_w,
        _wrap_angle(b[2] - a[2]),
    )


def _invert_relative_pose_2d(
    rel: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Invert a 2-D relative pose.

    If ``rel`` is the pose of ``B`` in ``A``'s frame, the result is the
    pose of ``A`` in ``B``'s frame. The detector returns
    closures as ``rel_pose = pose_of_match_in_query_frame``; the pose
    graph wants the *match → query* direction, hence this inversion.
    """
    rx, ry, ryaw = rel
    c = math.cos(ryaw)
    s = math.sin(ryaw)
    return (
        -(c * rx + s * ry),
        -(-s * rx + c * ry),
        _wrap_angle(-ryaw),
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
        from nav_msgs.msg import Odometry, Path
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
            self.declare_parameter("embedder_max_range", 10.0)
            self.declare_parameter("embedder_feature_mode", "rich")
            self.declare_parameter("odom_edge_information", 1.0)
            self.declare_parameter("loop_edge_information", 100.0)
            self.declare_parameter("optimised_path_frame", "map")
            self.declare_parameter("pose_graph_huber_delta", 1.0)
            self.declare_parameter("loop_closure_kernel", "cauchy")
            self.declare_parameter("loop_closure_kernel_scale", 1.0)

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
                str(self.get_parameter("embedder_type").value),
                max_range=float(
                    self.get_parameter("embedder_max_range").value
                ),
                feature_mode=str(
                    self.get_parameter("embedder_feature_mode").value
                ),
            )
            self._store = InMemoryRagStore()
            self._ingestor = MapIngestor(
                self._embedder, self._store, min_travel_distance=min_travel
            )
            self._query_engine = QueryEngine(self._embedder, self._store)
            self._detector = LoopClosureDetector(
                self._embedder, self._store, cfg
            )

            # Pose graph that will be back-propagated whenever a closure
            # fires. The first inserted submap becomes the gauge.
            self._pose_graph = PoseGraph2D()
            self._odom_info = float(
                self.get_parameter("odom_edge_information").value
            )
            self._loop_info = float(
                self.get_parameter("loop_edge_information").value
            )
            if self._odom_info <= 0.0 or self._loop_info <= 0.0:
                raise ValueError(
                    "edge information weights must be positive"
                )
            self._path_frame = str(
                self.get_parameter("optimised_path_frame").value
            )
            # Per-submap (id → ROS stamp) so we can re-stamp the path
            # poses after optimisation.
            self._submap_stamps: dict[int, "rclpy.time.Time"] = {}
            # Raw (un-optimised) odom pose at the time each submap was
            # emitted. The pose-graph's stored poses get rewritten by
            # ``optimise()``, so we have to keep the original odom
            # estimates here to compute consecutive odometry-edge
            # measurements against the *raw* trajectory rather than a
            # mix of optimised + raw, which would otherwise inject the
            # post-closure correction as fake drift on the next edge.
            self._submap_raw_poses: dict[int, tuple[float, float, float]] = {}
            self._last_submap_id: int | None = None

            self._last_pose: tuple[float, float, float] | None = None

            self.create_subscription(Odometry, "/odom", self._on_odom, 10)
            self.create_subscription(LaserScan, "/scan", self._on_scan, 10)
            self.create_service(Trigger, "/rag_slam/dump_size", self._on_dump_size)
            self._closure_pub = self.create_publisher(
                PoseStamped, "/rag_slam/loop_closures", 10
            )
            self._path_pub = self.create_publisher(
                Path, "/rag_slam/optimised_path", 10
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

            # Cartesian points for ICP. Reuse the LaserScan metadata
            # the message already carries; cap the range so spurious
            # max-range returns don't dominate the cloud.
            from rag_slam.icp import scan_to_points
            r_max = (
                msg.range_max if msg.range_max and msg.range_max > 0 else 30.0
            )
            r_min = msg.range_min if msg.range_min and msg.range_min > 0 else 0.05
            points = scan_to_points(
                msg.ranges,
                angle_min=msg.angle_min,
                angle_increment=msg.angle_increment,
                range_min=r_min,
                range_max=r_max,
            )
            submap = self._ingestor.maybe_emit_submap(
                ranges,
                pose=self._last_pose,
                timestamp=ts,
                lidar_points=points,
            )
            if submap is None:
                return

            sid, candidate = self._detector.ingest_submap(submap)

            # Lightweight progress log every 5 submaps so live demos
            # surface why closures may not be firing (top-k score, pose
            # distance to best non-recent match) without spamming.
            if (sid + 1) % 5 == 0:
                try:
                    vec = self._embedder.embed(submap.lidar_features)
                    top = self._store.query(vec, k=8)
                    diag: list[str] = []
                    for r in top:
                        eid = r.entry.id
                        sp = r.entry.metadata.get("pose")
                        d = (
                            f"{((submap.pose[0]-sp[0])**2 + (submap.pose[1]-sp[1])**2) ** 0.5:.2f}"
                            if sp is not None else "?"
                        )
                        diag.append(f"id={eid} s={r.score:.3f} dxy={d}")
                    self.get_logger().info(
                        f"submap #{sid} pose={submap.pose} store_size={len(self._store)} "
                        f"top8=[{' | '.join(diag)}]"
                    )
                except Exception as exc:  # pragma: no cover (diagnostic only)
                    self.get_logger().warn(f"diag log failed: {exc!r}")

            # Update the pose graph: every accepted submap is a node;
            # consecutive submaps get an odometry edge derived from
            # their stored poses. A loop closure (if any) goes in as a
            # higher-information edge and triggers an optimise.
            self._pose_graph.add_node(sid, submap.pose)
            self._submap_stamps[sid] = msg.header.stamp
            self._submap_raw_poses[sid] = submap.pose
            if self._last_submap_id is not None:
                prev_raw = self._submap_raw_poses.get(self._last_submap_id)
                if prev_raw is not None:
                    self._pose_graph.add_edge(
                        self._last_submap_id,
                        sid,
                        _relative_pose_2d(prev_raw, submap.pose),
                        information=self._odom_info,
                    )
            self._last_submap_id = sid

            if candidate is None:
                # No optimise needed — just publish the current
                # (un-optimised) trajectory so consumers see the new
                # node.
                self._publish_path(msg.header.stamp)
                return

            # Loop edge from match → query (i.e. measurement is the
            # *query* pose expressed in the *match* frame, which is
            # the inverse of the rel_pose the detector returns).
            inv = _invert_relative_pose_2d(candidate.rel_pose)
            kernel = str(self.get_parameter("loop_closure_kernel").value)
            kernel_scale = float(
                self.get_parameter("loop_closure_kernel_scale").value
            )
            try:
                self._pose_graph.add_edge(
                    candidate.match_id,
                    candidate.query_id,
                    inv,
                    information=self._loop_info,
                    robust=kernel,
                    robust_scale=kernel_scale,
                )
            except KeyError:
                # Either node fell out of the graph (shouldn't happen,
                # but the detector has its own filtering) — log and
                # skip the optimisation step.
                self.get_logger().warn(
                    f"loop closure references unknown node "
                    f"({candidate.match_id} or {candidate.query_id})"
                )
            else:
                hd = float(self.get_parameter("pose_graph_huber_delta").value)
                self._pose_graph.optimise(
                    max_iters=10,
                    huber_delta=(hd if hd > 0.0 else None),
                )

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

            # Publish the freshly-optimised trajectory.
            self._publish_path(msg.header.stamp)

        def _publish_path(self, stamp) -> None:
            """Publish the current pose-graph trajectory as ``nav_msgs/Path``."""
            path = Path()
            path.header.stamp = stamp
            path.header.frame_id = self._path_frame
            poses = self._pose_graph.poses()
            # Sort by node id so the path is in trajectory order
            # (insertion order = id order in our wiring).
            for nid in sorted(poses):
                x, y, yaw = poses[nid]
                ps = PoseStamped()
                ps.header.stamp = self._submap_stamps.get(nid, stamp)
                ps.header.frame_id = self._path_frame
                ps.pose.position.x = x
                ps.pose.position.y = y
                ps.pose.position.z = 0.0
                ps.pose.orientation.z = math.sin(yaw / 2.0)
                ps.pose.orientation.w = math.cos(yaw / 2.0)
                path.poses.append(ps)
            self._path_pub.publish(path)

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
