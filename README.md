# ragSlam

**ragSlam** is an experimental SLAM (Simultaneous Localization and Mapping)
system in which the map is stored as a Retrieval-Augmented Generation (RAG)
database. SLAM operations — place recognition, loop closure, semantic
queries, relocalization — are expressed as **queries against that
database** rather than as bespoke geometric pipelines.

Target stack: **ROS 2 (Humble) + Gazebo + RViz**, with a pure-Python core
that is testable without ROS installed.

> Status: **early scaffold**. Loop 1 of an iterative build. See
> [`.agent/loop_log.md`](.agent/loop_log.md) for what each loop has done
> and [`.agent/next.md`](.agent/next.md) for what is planned next.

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
├── .agent/                 # Agent loop state — bootstrap, log, next-loop seed
├── docs/                   # Design notes
├── gazebo/worlds/          # Gazebo world files
├── rviz/                   # RViz configs
├── ros2_ws/src/rag_slam/   # ROS 2 ament_python package (the actual code)
└── pyproject.toml          # Lets the pure-Python core be installed/tested
                            # without a ROS install
```

## Quickstart (pure-Python core, no ROS required)

```bash
# From the repo root
python -m pip install -e ros2_ws/src/rag_slam
python -m unittest discover ros2_ws/src/rag_slam/test
```

## Quickstart (ROS 2)

Requires ROS 2 Humble.

```bash
cd ros2_ws
colcon build --packages-select rag_slam
source install/setup.bash
ros2 run rag_slam rag_slam_node
```

The node currently subscribes to `/scan` (`sensor_msgs/LaserScan`) and
`/odom` (`nav_msgs/Odometry`) and exposes a `/rag_slam/query` service —
all behavior is still skeletal; see [`.agent/next.md`](.agent/next.md).

## License

Not yet chosen. Open an issue if you'd like to use this code in the
meantime.
