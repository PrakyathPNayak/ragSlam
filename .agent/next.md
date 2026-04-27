# Next Loop (10)
Robust-kernel polish:
1. Add per-edge `kernel: Literal["none","huber","cauchy"]` so odom edges always run plain L2.
2. Add Cauchy variant (`w = 1 / (1 + (r/k)^2)`).
3. Live-demo verification: confirm `optimised_path` deviates from raw odom precisely when the closure event fires (rosbag record + post-run plot).
