# Next Loop (12)
1. Live demo verification: rosbag record /odom + /rag_slam/optimised_path
   on a ~3-lap drive and confirm optimised path diverges visibly from raw
   odom whenever a closure fires.
2. Per-edge robust kernel flag (Cauchy/Huber-per-edge) so odom keeps L2.
3. Loop-closure tuning: only ~1 closure per run; widen min_score or
   recent_window after sweeping live-data scores.
