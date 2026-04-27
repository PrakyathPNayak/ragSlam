# Next Loop (13)
1. Live demo verification: rosbag /odom + /rag_slam/optimised_path during a ~3-lap drive; confirm divergence at closure events.
2. Loop-closure tuning sweep: only ~1 closure per run — check whether ICP residual threshold (0.25) is too strict for the toy lidar + cheap features.
3. rag_slam_node body itself still has no test (only its helpers); consider extracting the on_scan/on_odom flow into a ROS-free callable.
