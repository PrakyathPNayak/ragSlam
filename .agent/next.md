# Next Loop (11)
1. Either: per-edge `kernel` flag in PoseGraph (Cauchy variant), or
2. Live demo verification: capture `/rag_slam/optimised_path` vs `/odom`
   on rosbag during a drive that triggers a closure, plot deviation.
3. rag_slam_node still has zero unit tests — extract pure-python
   helpers (e.g. `_scan_to_points` math, ROS-free) into a module that
   can be tested without the rclpy dependency.
