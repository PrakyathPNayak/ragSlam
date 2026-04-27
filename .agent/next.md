# Loop 9 seed

## Highest-leverage next problem
ICP gates closures but very few fire (1 in the validation run). Two
likely causes need investigation:

1. **Demo trajectory rarely revisits**: with side=3m, laps=2, odom
   drift carries the robot off the original path before it returns.
   Few real revisit candidates → few closures.
2. **ICP threshold tuning**: `icp_min_inlier_ratio=0.4` may be too
   strict for the noisy gz LiDAR (1024 samples / scan but with
   simulated noise). Same place at slightly different yaw could miss.

## Plan options
- **A. Improve trajectory**: tighter loop (smaller side or slower
  speed) so robot crosses its own path multiple times in one teleop
  run.
- **B. Tune ICP thresholds**: lower `icp_min_inlier_ratio` to ~0.25,
  bump `icp_max_correspondence_distance` to 0.8.
- **C. Pose-graph robust kernels**: even with verified closures the
  graph optimizer treats every edge identically. Add Cauchy / Huber
  loss in `pose_graph.py` so the few verified loops actually shape
  the optimised path.

Strongest impact is probably **A** (without revisits there's nothing
to verify) followed by **C** (without robust kernels the verified
closures don't visibly correct drift on the optimised_path topic).
