# Seed for loop 3

> Read this first. Then read `.agent/loop_log.md` (especially the Loop 2
> entry) and `.agent/bootstrap.md`. Then pick **exactly one** focus.

## Recommended focus for loop 3: Gazebo end-to-end smoke test

Loop 2 made the core algorithm load-bearing. Loop 3's job is to prove it
runs against actual ROS 2 traffic, not just synthetic dataclasses.

### Tasks

1. Add a `launch/` directory with `rag_slam_demo.launch.py` that:
   - Starts Gazebo with `gazebo/worlds/empty_room.world` plus a turtlebot3
     (or any small differential-drive model that's already in `apt`).
   - Launches `rag_slam_node`.
   - Optionally launches RViz with the existing `rviz/rag_slam.rviz`.
2. Flesh out `gazebo/worlds/empty_room.world` with at least 4 visually
   distinct landmarks placed in a rectangular loop so the robot can drive
   around and revisit the start.
3. Add a small `scripts/teleop_loop.py` (no ROS required at import time —
   spawn a `subprocess` that runs `ros2 topic pub` for a fixed cmd_vel
   trajectory). Used as a non-interactive way to drive the loop.
4. Add an integration test (only run when `RAG_SLAM_ENABLE_ROS_TESTS=1`)
   under `ros2_ws/src/rag_slam/test/test_integration_ros.py` that:
   - Imports `rclpy`.
   - Builds and runs the node via `launch_testing` for ~30 s.
   - Asserts at least one message arrives on `/rag_slam/loop_closures`.
5. Document the demo flow at the top of `README.md` ("Try it out").

### Out of scope for loop 3

- A real SLAM-quality scan-matcher / ICP (loop 4).
- Pose-graph optimisation consuming the closures (loop 4+).
- Real embedding model (loop 5+).
- A FAISS / Qdrant backend (loop 5+).

## Alternative focuses (if loop-3 author disagrees)

- **A: Real geometric verifier.** Replace the pose-distance gate in
  `LoopClosureDetector` with an ICP-style refinement on the stored
  `lidar_features`. Highest research value but only useful once loop 3
  is producing real LiDAR data.
- **B: CI.** Add `.github/workflows/python-tests.yml` running
  `unittest discover` on Python 3.10 + 3.11. Cheap; do this at the start
  of loop 3 if there's time.
- **C: Hierarchical memory.** Add a 2-level (region/global) index in
  `RagStore`. High payoff long-term; defer until trajectory length is
  actually a problem.

## Invariants to preserve (still)

- Vector store and embedder stay behind their ABCs; no concrete-backend
  imports outside the modules that define them.
- All new code carries at least one test.
- Pure-Python core MUST keep importing without ROS installed (test it
  with `python -c "import rag_slam, rag_slam.rag_slam_node"` — both
  must succeed).
- New runtime deps require updating both `pyproject.toml` and
  `package.xml`.
- `.agent/loop_log.md` is append-only.

## Notes for loop 3

- The `LoopClosureCandidate.rel_pose` field is computed from stored
  poses only. Once loop 3 produces real LiDAR data, the alternative
  focus A becomes the right next step instead of more wiring.
- The current `HashProjectionEmbedder` will not give meaningful
  similarity on raw LiDAR ranges — two scans of the same place taken at
  slightly different yaws will hash to uncorrelated vectors. This is
  fine for the loop-2 unit tests (they replay identical descriptors)
  but **you will see no closures in Gazebo with the default embedder.**
  Either accept that for the smoke test (just verify the pipeline runs)
  or wire in alternative focus B/C from loop 2 (sentence-transformers /
  CLIP) as part of loop 3.
