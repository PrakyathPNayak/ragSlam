# ragSlam

**ragSlam** is an experimental SLAM (Simultaneous Localization and Mapping)
system in which the map is stored as a Retrieval-Augmented Generation (RAG)
database. SLAM operations — place recognition, loop closure, semantic
queries, relocalization — are expressed as **queries against that
database** rather than as bespoke geometric pipelines.

Target stack: **ROS 2 (Jazzy) + Gazebo Harmonic + RViz**, with a
pure-Python core that is testable without ROS installed.

> Status: **early scaffold**. See [`.agent/loop_log.md`](.agent/loop_log.md)
> for what each iteration has done and [`.agent/next.md`](.agent/next.md)
> for what is planned next.

## Why another SLAM-with-RAG project?

Two recent works frame the space:

- **RAG-SLAM** ([arXiv:2409.13682](https://arxiv.org/abs/2409.13682))
- **Embodied-RAG** (Xie et al., [project page](https://quanting-xie.github.io/Embodied-RAG-web))

Both are promising but leave clear gaps. ragSlam targets, in priority order:

1. Loop closure expressed as a top-k retrieval query with a thin
   geometric-verification step.
2. Hierarchical / multi-resolution memory so retrieval cost stays
   sub-linear in trajectory length.
3. Geometry-aware retrieval (filter by current pose prior, not just
   embedding similarity).
4. Memory consolidation / pruning to fight memory staleness.
5. A reproducible Gazebo benchmark for RAG-SLAM variants.

Full discussion: [`docs/design.md`](docs/design.md).

## Repository layout

```
ragSlam/
├── .agent/                      # Agent loop state — bootstrap, log, next-loop seed
├── docs/                        # Design notes
├── gazebo/worlds/               # Gazebo world files (loop demo lives here)
├── rviz/                        # RViz configs
├── ros2_ws/src/rag_slam/        # ROS 2 ament_python package
│   ├── rag_slam/                #   pure-Python core + ROS node
│   │   └── scripts/             #   helper executables (e.g. teleop_loop)
│   ├── launch/                  #   launch files
│   └── test/                    #   unit + opt-in integration tests
└── pyproject.toml               # Lets the pure-Python core install/test
                                 # without a ROS install
```

## Quickstart (pure-Python core, no ROS required)

```bash
# From the repo root
python -m pip install -e ros2_ws/src/rag_slam
python -m unittest discover ros2_ws/src/rag_slam/test
```

## Quickstart (ROS 2)

Requires ROS 2 Jazzy (which ships with Gazebo Harmonic / `gz-sim` and
the `ros_gz_sim` + `ros_gz_bridge` packages).

```bash
cd ros2_ws
colcon build --packages-select rag_slam
source install/setup.bash
ros2 run rag_slam rag_slam_node
```

The node subscribes to `/scan` (`sensor_msgs/LaserScan`) and `/odom`
(`nav_msgs/Odometry`), publishes detected loop closures as
`geometry_msgs/PoseStamped` on `/rag_slam/loop_closures`, and exposes
the smoke-test service `/rag_slam/dump_size` (`std_srvs/Trigger`).

## Try it out (Gazebo demo)

The loop-3 demo brings up a small Gazebo world with four
visually-distinct landmarks placed in a rectangular loop, runs the
ragSlam node, and (optionally) drives the robot around the loop with a
non-interactive teleop script so loop closures actually fire. The
default embedder is the loop-4
[Scan-Context-style](#embedders) rotation-invariant geometric embedder,
so closures fire even when the robot revisits a place facing a
different direction than the first visit.

```bash
# Terminal A — launch Gazebo + rag_slam_node (+ optionally RViz, teleop)
ros2 launch rag_slam rag_slam_demo.launch.py rviz:=true teleop:=true

# Terminal B — watch detected closures
ros2 topic echo /rag_slam/loop_closures

# Terminal C — watch the back-propagated trajectory (loop 5)
ros2 topic echo /rag_slam/optimised_path
```

The node maintains a 2-D pose graph internally:

* every accepted submap is added as a node,
* consecutive submaps get an odometry edge (information weight
  `odom_edge_information`, default `1.0`),
* every accepted loop closure adds a high-weight edge (information
  weight `loop_edge_information`, default `100.0`) and triggers a
  Gauss-Newton optimisation pass.

The optimised trajectory is published as `nav_msgs/Path` on
`/rag_slam/optimised_path` in the frame given by `optimised_path_frame`
(default `map`).

### Embedders

The node exposes an `embedder_type` parameter:

| value | description |
| --- | --- |
| `scan_context` (default) | Loop-4 rotation-invariant geometric embedder. Bins the LiDAR sweep into a ring × sector matrix and outputs the row-wise L2-norm "ring key". Robust to yaw changes by construction. |
| `hash` | Loop-1 BLAKE2b hash projection. Deterministic and offline, but its output for a single place changes when the robot's yaw changes — closures fire only on near-perfect re-traversals. Kept for backward compatibility. |

```bash
ros2 launch rag_slam rag_slam_demo.launch.py embedder_type:=hash
```

### Opt-in ROS integration test

Most unit tests run without ROS installed. The launch-system smoke test
is gated behind an environment variable so it doesn't break plain-Python
contributors:

```bash
RAG_SLAM_ENABLE_ROS_TESTS=1 python -m unittest discover ros2_ws/src/rag_slam/test
```

## License

Not yet chosen. Open an issue if you'd like to use this code in the
meantime.
