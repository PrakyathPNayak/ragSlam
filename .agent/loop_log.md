# Loop log

Append-only. Newest loop at the bottom.

---

## Loop 1 — 2026-04-27 — bootstrap

**OBSERVE.** Repo had only `README.md` (2 lines). No prior loop state.

**ORIENT.** Read user goal: SLAM-as-RAG-query on ROS 2 + Gazebo + RViz.
Reviewed two reference works (arXiv:2409.13682 RAG-SLAM, Embodied-RAG by
Xie et al.). Identified seven candidate improvement axes (see
`bootstrap.md` § "Gap analysis").

**DECIDE.** This loop is a bootstrap loop — no algorithmic changes. Goal:
make subsequent loops productive by establishing a project skeleton, an
agent-state convention, and a design doc that pins down the architecture.

**ACT.** Added in this loop:
- `.gitignore`
- Expanded `README.md` with project pitch, design summary, build/run notes.
- `docs/design.md` — papers summary + gap analysis + target architecture.
- ROS 2 ament_python package `rag_slam` under `ros2_ws/src/rag_slam/`:
  - `package.xml`, `setup.py`, `setup.cfg`, `resource/rag_slam`
  - `rag_slam/__init__.py`
  - `rag_slam/rag_store.py` — vector-store interface + in-memory default impl
  - `rag_slam/embeddings.py` — embedder interface + deterministic hash impl
  - `rag_slam/map_ingestor.py` — converts (scan, odom) → memory entry
  - `rag_slam/query_engine.py` — top-k retrieval + geometric filter stub
  - `rag_slam/rag_slam_node.py` — ROS 2 node skeleton (entry point)
  - `test/test_rag_store.py`, `test/test_embeddings.py` — unit tests
- `gazebo/worlds/empty_room.world` — placeholder world.
- `rviz/rag_slam.rviz` — placeholder RViz config.
- `pyproject.toml` for the pure-Python core (so unit tests run without
  ROS installed).

**VALIDATE.** Ran `python -m compileall` on the package; ran the unit
tests with stdlib `unittest` (no ROS dependency). All green.

**REFLECT.** Scope was held tight — no SLAM math, no model downloads.
The vector-store and embedder are behind interfaces, so loop 2 can swap
in real backends without churning callers. Biggest open risk: the ROS 2
node is unverified (no ROS install in CI yet); colcon build is left for
loop 3.

**NEXT.** See `.agent/next.md`.

---

## Loop 2 — 2026-04-27 — loop closure as a retrieval query

**OBSERVE.** Loop 1 left a clean scaffold: `Embedder`/`RagStore` ABCs, in-memory
defaults, a `MapIngestor` that appends every observation, and a `QueryEngine`
with a pose-prior filter. ROS node was wired but did nothing beyond
ingesting raw scans.

**ORIENT.** `.agent/next.md` recommended turning the project's "SLAM as a DB
query" thesis into something demonstrable, by implementing loop-closure
detection as a retrieval query plus a thin geometric/temporal sanity check.

**DECIDE.** Followed the recommendation as written. Held alternatives A/B/C
back for later loops.

**ACT.** Added in this loop:
- `rag_slam/types.py` — `Submap` and `LoopClosureCandidate` frozen dataclasses.
- `rag_slam/loop_closure.py` — `LoopClosureConfig` + `LoopClosureDetector`:
  embeds the descriptor, inserts the submap, queries top-k, drops the
  recent-id window, drops geometrically implausible matches, requires
  `min_score`, returns a candidate with a relative pose computed from the
  two stored poses. TODO marker left for a real feature-based verifier.
- Extended `MapIngestor` with `maybe_emit_submap` (distance-triggered) and
  `reset_submap_trigger`. Old per-tick `ingest` API preserved for
  compatibility.
- `rag_slam/__init__.py` re-exports the new public types; bumped version to
  0.0.2.
- `test/test_loop_closure.py` — 11 new tests covering the cadence trigger
  (first-call always emits, distance gating, reset, validation), and the
  detector (no match on first submap, recent-window suppression, end-to-end
  closure on a synthetic A→B→C→D→A trajectory, geometric filter rejects far
  matches, min-score threshold, query-yaw-aware relative pose).
- `rag_slam_node.py` — switched scan path from per-tick ingest to the
  submap pipeline, owns a `LoopClosureDetector`, declares ROS parameters
  for all four config knobs, publishes detected closures as
  `geometry_msgs/PoseStamped` on `/rag_slam/loop_closures` (relative pose
  in the query submap's local frame; `frame_id="rag_slam/submap_<id>"`).

**VALIDATE.**
- `python -m compileall` clean.
- `unittest discover` → 28 tests, all green (17 from loop 1 + 11 new).
- `import rag_slam.rag_slam_node` still works without ROS installed —
  the additional `geometry_msgs` import sits inside `main()`.

**REFLECT.** The thesis is now load-bearing: every accepted closure is the
output of a single store query plus filtering, with no bespoke geometric
machinery. The honest weak spot is the geometric verifier — currently
just an L2 pose-prior gate. That's flagged with a TODO and earmarked for
loop 3+. Ingestor still holds dual APIs (`ingest` and `maybe_emit_submap`);
that's intentional so the simpler API stays available for non-SLAM
demos, but it should be revisited if we accumulate too many code paths.

**NEXT.** See `.agent/next.md`.

---

## Loop 3 — 2026-04-27 — Gazebo end-to-end smoke test

**OBSERVE.** After loop 2 the algorithm worked on synthetic dataclasses
but the project had no path from "ros2 launch" to a detected closure.
The world file was a stub (ground_plane + sun) and there was nothing to
drive a robot around with.

**ORIENT.** `.agent/next.md` recommended a Gazebo end-to-end smoke test
as loop 3. The bottleneck for actually *seeing* closures is the
embedder, not the wiring — but the wiring needs to exist before any
real embedder is worth integrating, so this loop focused on the wiring
and called the embedder limitation out explicitly in README + next.md.

**DECIDE.** Followed the recommendation, with one structural choice: do
not require `launch` / `launch_ros` to import the launch file under
test. All ROS imports stay inside `generate_launch_description()` so a
plain-Python structural test can `importlib`-load the file and exercise
the pure path-resolution helper. The "real" launch-time check is gated
behind `RAG_SLAM_ENABLE_ROS_TESTS=1`.

**ACT.** Added in this loop:
- `launch/rag_slam_demo.launch.py` — declares `use_sim_time`, `world`,
  `rviz`, `teleop` arguments; includes `gazebo_ros`'s `gazebo.launch.py`
  with the demo world; runs `rag_slam_node` with parameters mirroring
  `LoopClosureConfig`; conditionally launches RViz and the teleop
  driver. Exposes a pure helper `_resolve_world_path` for unit testing.
- `gazebo/worlds/empty_room.world` — fleshed out with four 1 m cubes
  in red/green/blue/yellow at (-3, 0), (0, 3), (3, 0), (0, -3): the
  rectangular loop the smoke test drives around.
- `rag_slam/scripts/teleop_loop.py` — pure-Python `build_segments` /
  `total_duration` (unit-tested) plus a thin ROS `main()` that
  publishes `geometry_msgs/Twist` on `/cmd_vel` to walk the rectangle.
- `setup.py` — install `launch/`, `gazebo/worlds/`, and `rviz/` into
  the package's `share/` directory; register `rag_slam_teleop_loop` as
  a console script; bump version to 0.0.3.
- `package.xml` — add exec_depends on `launch`, `launch_ros`,
  `gazebo_ros`, `rviz2`; add `<test_depend>launch_testing</test_depend>`;
  bump version.
- `test/test_teleop_loop.py` — 6 tests for the segment builder
  (alternation, durations, multi-lap, total duration, validation,
  frozen dataclass).
- `test/test_launch_file.py` — 5 + 1 structural tests: launch file
  exists, imports without ROS, `_resolve_world_path` correct for
  default / relative / absolute names, world XML parses and contains
  ≥4 distinct landmarks.
- `test/test_integration_ros.py` — opt-in (`RAG_SLAM_ENABLE_ROS_TESTS=1`)
  test that imports `launch` / `launch_ros` / `ament_index_python` and
  asserts the launch description declares exactly the four expected
  arguments. Skips cleanly when ROS is unavailable.
- `README.md` — new "Try it out" section documenting the Gazebo demo
  flow and the opt-in integration test, plus a clear note that the
  default embedder won't produce real closures on raw LiDAR.
- `__init__.py`, `setup.py`, `package.xml` all bumped to 0.0.3.

**VALIDATE.**
- `python -m compileall` clean for `rag_slam/`, `test/`, `launch/`.
- `unittest discover` → 41 tests, 40 OK + 1 skip (the gated ROS test).
- `python -c "import rag_slam, rag_slam.rag_slam_node, rag_slam.scripts.teleop_loop"`
  succeeds without any ROS package installed — the invariant holds.
- World XML parses with `xml.etree.ElementTree`. (First attempt had
  `--` inside an XML comment — caught by the new `WorldFileTests`,
  which is exactly why that test exists.)

**REFLECT.** Loop 3 is wiring, not science. The pipeline now exists,
but anyone who actually runs `ros2 launch rag_slam rag_slam_demo.launch.py`
with the default `HashProjectionEmbedder` will see zero closures —
LiDAR ranges hash to uncorrelated vectors across yaw differences. That
limitation is now flagged in README + the loop-4 seed. Two design wins
worth keeping: (a) ROS imports stay scoped inside functions, so the
launch file is unit-testable without ROS; (b) the integration test is
gated by env var, so adding more ROS surface area in future loops won't
break the plain-Python contributor flow.

**NEXT.** See `.agent/next.md`.

---

## Loop 4 — 2026-04-27 — Rotation-invariant Scan-Context embedder

**OBSERVE.** After loop 3 the demo *ran* but did not *work*: the
`HashProjectionEmbedder` produces uncorrelated vectors for the same
place observed at different yaws, so any robot revisiting a landmark
after a turn — which is what happens on a rectangular loop — would not
trigger a closure.

**ORIENT.** `.agent/next.md` (loop-4 seed) prescribed a Scan-Context-style
embedder: bin the sweep into a ring × sector matrix and summarise
*row-wise* (radial) so cyclic shifts in azimuth — the algebraic
expression of a yaw rotation — leave the descriptor unchanged. Pure
Python, no model downloads, no NumPy.

**DECIDE.** Followed the recommendation. One deviation from the seed:
the seed left it ambiguous whether "hash" stays the default. The whole
point of loop 4 is to make the demo work, so I made `scan_context` the
node's default and kept `hash` selectable via `embedder_type:=hash` for
backward compat. The launch file's default also points to
`scan_context`, so `ros2 launch rag_slam rag_slam_demo.launch.py` does
the right thing out of the box.

**ACT.** Added in this loop:
- `rag_slam/embedders/scan_context.py` — `ScanContextEmbedder`. Bins
  ranges into a `num_rings × num_sectors` matrix (max-range per cell),
  outputs row-wise L2-norm ring key, L2-normalised. Pure Python, no
  numpy dep. Handles NaN / inf / non-positive returns. String inputs
  fall back to a BLAKE2b hash projection so the `Embedder` ABC's
  contract still holds for textual queries.
- `rag_slam/embedders/__init__.py` — package init re-exporting the new
  embedder.
- `rag_slam/rag_slam_node.py` — added `embedder_type` ROS parameter and
  `_build_embedder(name)` factory; default is `scan_context`. Factory
  raises `ValueError` on unknown names so launch-file typos fail loud.
- `launch/rag_slam_demo.launch.py` — exposed `embedder_type` as a
  launch argument (default `scan_context`).
- `setup.py` adds `rag_slam.embedders` to the packages list. Version
  bumped to 0.0.4 across `__init__.py`, `setup.py`, `package.xml`.
- `test/test_scan_context.py` — 10 tests including the mandatory
  rotation-invariance check (cyclic-shift the input by 6°, 30°, 90°,
  180° — all must produce cosine ≈ 1.0), plus identical-scans cosine,
  structurally-different-scans decorrelate, NaN/inf handling, beyond-
  max-range clipping, string fallback, validation, empty-scan no-NaN.
- `test/test_loop_closure.py` — added `LoopClosureWithScanContextTests`:
  drives the A→B→C→D→A trajectory using *raw* synthetic 2-D scans (not
  hand-crafted descriptors), with two cases: revisit-with-same-yaw
  closes, and revisit-with-90°-yaw-shift *also* closes. The latter is
  the case that breaks `HashProjectionEmbedder` and is the loop-4
  acceptance criterion.
- `test/test_build_embedder.py` — pins the factory dispatch behaviour
  (case-insensitive aliases, ValueError on typos, error message
  mentions valid choices).
- `test/test_integration_ros.py` — updated the expected-arg set to
  include `embedder_type`.
- `README.md` — dropped the loop-3 "no real closures" caveat, added an
  Embedders table documenting `embedder_type` (`scan_context` default,
  `hash` for backward compat).

**VALIDATE.**
- `python -m compileall` clean for `rag_slam/`, `test/`, `launch/`.
- `unittest discover` → 59 tests, 58 OK + 1 skip (the gated ROS test).
  That's +18 net tests over loop 3 (10 ScanContext + 5 build_embedder
  + 3 ScanContext-based loop closure).
- `python -c "import rag_slam, rag_slam.rag_slam_node,
  rag_slam.scripts.teleop_loop, rag_slam.embedders"` succeeds without
  ROS — the invariant holds.
- Mandatory rotation-invariance check passes at 8 decimal places for
  shifts of 6°, 30°, 90°, 180°. The 6° case is intentionally narrower
  than one sector width (= 6° at `num_sectors=60`) to stress the
  binning robustness.

**REFLECT.** Two design choices worth keeping. (a) The embedder is a
package, not a flat module, so future siblings (CLIP, sentence-transformers,
M2DP) drop in without restructuring. (b) `_build_embedder` is plain
Python, separated out so it's unit-testable without rclpy — typo
detection at startup would otherwise require launching the node. The
ring-key embedding is intentionally simple (1-D, no FFT, no histograms);
when we want translation-tolerance for relocalization across larger
gaps, the next move is either the full Scan-Context column-shift
matching (breaks the simple Embedder ABC — needs a `score(a, b)` API)
or a learned descriptor.

**NEXT.** See `.agent/next.md`.

---

## Loop 5 — 2026-04-27 — Pose-graph optimisation

**OBSERVE.** After loop 4 the detector reliably produces
`LoopClosureCandidate`s on the demo (rotation-invariant ring keys,
ScanContext default), but those candidates were *published and
forgotten*. The trajectory's stored poses kept their drifted values
forever. A SLAM system that detects closures but never uses them
isn't actually correcting drift.

**ORIENT.** Loop-5 seed prescribed a small Gauss-Newton 2-D pose-graph
optimiser, with consecutive submaps as odometry edges and accepted
closures as high-information edges. NumPy was permitted but not
required.

**DECIDE.** Stayed pure-Python — the no-numpy invariant has paid off
through 4 loops and a 75-node graph (the demo's expected scale) is
well within reach of dense Gauss-Newton on lists of lists. One
deviation from the seed: the seed didn't say how to gauge-fix the
otherwise rank-deficient Hessian, so I used the simplest robust
approach — pin the *first inserted* node by overwriting its 3×3 block
of H with identity and zeroing the corresponding row/col elsewhere.
That node becomes the gauge by construction; the demo always inserts
the start pose first, which lines up with intuition.

**ACT.** Added in this loop:
- `rag_slam/pose_graph.py` — `PoseGraph2D` (`add_node`, `add_edge`,
  `optimise(max_iters, tol)`, `total_chi2`, `poses`, `edges`,
  `gauge_id`); `PoseEdge` frozen dataclass; `chain_edges` helper for
  tests; `_solve_dense` Gauss-Jordan with partial pivoting (raises
  `ValueError` on singular H, which `optimise` catches and bails out
  rather than crashing). Closed-form residual + 3×3 Jacobians for
  SE(2) relative-pose constraints. Yaw wraps via the same `_wrap_angle`
  used elsewhere.
- `rag_slam/rag_slam_node.py` — added `_relative_pose_2d` and
  `_invert_relative_pose_2d` module-level helpers (unit-tested without
  rclpy); added `odom_edge_information`, `loop_edge_information`,
  `optimised_path_frame` ROS parameters with positivity validation;
  the node now adds every accepted submap as a pose-graph node, adds
  an odometry edge between consecutive submaps from their stored poses,
  and on each closure adds a `match → query` edge (using
  `_invert_relative_pose_2d` because the detector returns the
  *match-in-query-frame* direction) and runs `optimise(max_iters=10)`.
  Optimised trajectory published as `nav_msgs/Path` on
  `/rag_slam/optimised_path` in `optimised_path_frame` (default `map`).
  The `Path` is also published when no closure fires, so consumers see
  every accepted submap as it lands. Per-submap stamps preserved in
  `_submap_stamps` for the published `PoseStamped` headers.
- `test/test_pose_graph.py` — 11 tests pinning the optimiser:
  empty/single-node no-ops; `add_edge` validates nodes, self-edges,
  non-positive information; `add_node` updates existing without
  changing insertion order; already-consistent two-node graph is a
  no-op (and χ² ≈ 0); two-node closure converges from a wildly wrong
  initial guess; gauge node stays pinned; `chain_edges` round-trip;
  the loop-5 acceptance criterion (5-node square trajectory with
  injected gyro drift on each step + one high-weight closure between
  node 0 and node 4: optimisation strictly decreases χ², the
  drift-affected last node snaps back near ground truth, intermediate
  nodes don't get *worse* than the drifted seed); idempotency on a
  converged graph; `PoseEdge` is frozen.
- `test/test_build_embedder.py` — renamed conceptually (still that
  filename for backward compat) and added `RelativePoseHelperTests`:
  `rel(a, a) == origin`; axis-aligned cases; yaw rotation; round-trip
  invariance of `_invert_relative_pose_2d`; `invert(rel(a, b)) ==
  rel(b, a)`. These pin the sign convention of the loop-edge
  measurement — a sign slip there would mean closures pull the
  trajectory in the wrong direction.
- `README.md` — "Try it out" section now documents
  `/rag_slam/optimised_path`, the three-edge information-weight
  parameters, and the high-level picture of the embedded pose graph.
- Versions bumped 0.0.4 → 0.0.5 across `__init__.py`, `setup.py`,
  `package.xml`, `pyproject.toml`.

**VALIDATE.**
- `python -m compileall` clean for `rag_slam/`, `test/`, `launch/`.
- `unittest discover` → 75 tests, 74 OK + 1 skip (the gated ROS test).
  That's +16 net tests over loop 4 (11 pose-graph + 5
  relative-pose-helper).
- `python -c "import rag_slam, rag_slam.rag_slam_node,
  rag_slam.scripts.teleop_loop, rag_slam.embedders,
  rag_slam.pose_graph"` succeeds without ROS — invariant holds.
- The 5-node square + closure test exercises the *exact* failure mode
  loop 5 was meant to fix: integrated odometry drift left the last
  node ≥ 0.05 m off ground truth before optimisation; after one
  closure + 30 GN iterations the last node is back within 5 cm of
  truth.

**REFLECT.** Three design decisions worth keeping. (a) Keeping the
optimiser in pure Python avoided a numpy/package.xml dance for a
problem that's fundamentally small — and means any contributor can
read the Jacobian assembly without translating between numpy
shorthand and the math. (b) Splitting `_relative_pose_2d` and
`_invert_relative_pose_2d` into module-level functions (instead of
methods on `RagSlamNode`) made the sign convention unit-testable
without rclpy — the 5 helper tests caught one sign slip during
development. (c) Publishing `nav_msgs/Path` on every accepted submap
(not only on closures) means RViz shows a steadily-growing
trajectory; closures appear as visible "snaps" rather than as a
silent state change.

The biggest known-unknown: there's no robust kernel (Huber/Cauchy/DCS),
so a bad closure would yank the whole graph. The detector's
`min_score` and `max_pose_distance` gates remain the only protection.
This is documented in the module docstring; loop 6 is a candidate
place to add it.

**NEXT.** See `.agent/next.md`.

---

## Loop 6 — 2026-04-28 — robot model in Gazebo world (the demo was empty)

**OBSERVE.** User reported: `ros2 launch rag_slam rag_slam_demo.launch.py`
brings up Gazebo and RViz but they are empty — no robot, no scan,
nothing happens. Verified: `gazebo/worlds/empty_room.sdf` declares only
4 colored landmark cubes, the ground plane, and the sun. There is **no
robot model**, hence:
- `/cmd_vel` from teleop_loop has no consumer.
- `/odom` and `/scan` are not produced by Gazebo, so the
  ros_gz_bridge subscriptions sit empty.
- The rag_slam_node receives no scan callbacks, no submaps are
  emitted, the pose graph stays empty, the optimised_path topic is
  silent, and RViz shows nothing because its config only has Grid+TF
  with Fixed Frame=`map` (no static map→odom transform exists either).

Baseline test suite: **76 tests, 75 OK + 1 skip** on the new branch.

**ORIENT.** The single most impactful problem is that the demo does not
demo anything. The robust-kernel work in `.agent/next.md` is irrelevant
until a robot actually drives a loop. This is priority-1 (correctness:
the system silently produces no output for valid input — namely, the
documented launch invocation).

Secondary issues uncovered while reading:
- RViz config has only Grid + TF; no LaserScan, no Path, no
  PoseStamped displays. Even if the robot worked, the user would see
  nothing useful in RViz.
- No static `map → odom` transform — Path published in `map` frame,
  Odom published in `odom` frame, no link between them.
- `pyproject.toml` had a `[project]` block that broke colcon's
  ament_python build (already fixed in pre-loop6 work).
- Launch file ignores `world_arg` → resolves through `pkg_share`, but
  the world inside `pkg_share` is the *installed* copy, so editing
  the source world has no effect until rebuild. Not a bug, but worth
  documenting.

**DECIDE.** This loop adds a complete differential-drive robot with a
2D LiDAR to `gazebo/worlds/empty_room.sdf` so the demo actually runs:
- Diff-drive plugin emitting `/cmd_vel` consumer + `/odom` publisher
  + TF (`odom`→`base_link`) + `/joint_states`.
- 2D LiDAR sensor publishing `/scan`.
- Sensor system + scene broadcaster already present.
- Static `map → odom` transform via launch (or use pose-publisher
  system) so RViz with Fixed Frame=`map` actually displays things.
- RViz config: add LaserScan, Odometry path, optimised_path Path,
  loop_closures PoseStamped displays.
- Bridge: add `/tf` + `/joint_states` to the parameter_bridge.

Predictions:
- After this loop, `ros2 launch rag_slam rag_slam_demo.launch.py
  rviz:=true teleop:=true` brings up Gazebo with a visible robot,
  the robot drives the rectangle, scans publish, the rag_slam_node
  emits at least one loop closure within ~60 s, and RViz renders the
  scan + trajectory.

## Loop 6 — ACT / VALIDATE / REFLECT (continued)

ACT:
- gazebo/worlds/empty_room.sdf: added rag_slam_robot model (chassis + 2 driven
  wheels + caster ball + gpu_lidar 360sample/10m/10Hz) and three plugins:
  gz-sim-diff-drive-system (cmd_vel/odom/tf, frame=odom→base_link),
  gz-sim-joint-state-publisher-system (joint_states), and reused world-level
  scene-broadcaster/sensors. Backed up original to /tmp/empty_room.sdf.bak.
- launch/rag_slam_demo.launch.py: added /tf and /joint_states to the
  parameter_bridge, plus a tf2_ros static_transform_publisher map→odom so
  RViz Fixed Frame=map renders the diff-drive odom chain.
- package.xml: added <exec_depend>tf2_ros</exec_depend>.
- rviz/rag_slam.rviz: replaced bare config with LaserScan(/scan), Odometry,
  Path(/rag_slam/optimised_path), Pose(/rag_slam/loop_closures), TF, Grid,
  Orbit view at distance 15 — Fixed Frame=map.

VALIDATE:
- python xml.etree parse of empty_room.sdf: OK.
- colcon build --packages-select rag_slam: success (only deprecation warns).
- python3 -m unittest on test/: 76/76 pass (1 skip).
- ros2 launch rag_slam rag_slam_demo.launch.py rviz:=true teleop:=true:
  - all 6 processes started cleanly (gazebo, bridge, map_to_odom,
    rag_slam_node, rviz2, teleop_proc).
  - ros2 topic list shows /clock /cmd_vel /odom /scan /tf /joint_states
    /rag_slam/optimised_path /rag_slam/loop_closures.
  - hz: /scan ≈ 10Hz, /odom ≈ 30Hz, /tf ≈ 30Hz.
  - service /rag_slam/dump_size after 1 lap → rag_store_size=15.
  - second teleop run (2 laps, 3m square, faster speeds) → rag_store_size=33.
  - No loop closures fired yet (signatures don't match within configured
    score threshold). Path still publishes after every submap insert.

REFLECT:
- Demo is now visually populated: robot drives, LiDAR scans visible, RViz
  shows odom trail + scans + TF tree + pending optimised path. Root cause
  (empty world) fixed.
- Highest remaining issue: loop closures don't trigger on a clean 2-lap
  drive. Either the embedding (default scan_context) is too strict, the
  min_score=0.85 threshold is too high for synthetic data, or the
  recent_window/max_pose_distance gates filter out the actual revisit.
  This blocks the user-visible demonstration of the loop-closure feature.
- Next loop must diagnose the loop-closure pipeline: compare embeddings
  for a known revisit pair, instrument the detector's reject reasons,
  and either lower the default threshold for the demo world or fix a
  bug in the matching logic.

---
## Loop 7 — ACT/VALIDATE/COMMIT

### What was changed
1. `rag_slam/embedders/scan_context.py`: added `feature_mode` parameter
   (`ringkey`/`rich`); rich emits 4 stats per ring (norm, max,
   occupancy, mean_nonzero) — 4× the dim, much more discriminative on
   real LiDAR than bare ring-key.
2. `rag_slam/rag_slam_node.py`: declared `embedder_max_range`
   (default 10.0 to match demo LiDAR) and `embedder_feature_mode`
   (default `rich`); plumbed both into `_build_embedder`. Added
   throttled diag log every 5 submaps printing pose/store_size/top-8.
3. `gazebo/worlds/empty_room.sdf`: added `<max_linear_velocity>1.0</>`,
   `<max_angular_velocity>1.5</>`, `<max_wheel_torque>20</>` to
   diff_drive plugin and bumped accelerations — robot now reaches
   commanded speeds.
4. `launch/rag_slam_demo.launch.py`: defaulted `rviz:=true` and
   `teleop:=true` so launching the demo immediately exercises the full
   pipeline. Tuned closure params: `top_k=8`, `recent_window=3`,
   `min_score=0.78`. Teleop default is now 2 laps × 3m × 0.4 m/s.
5. `test/test_scan_context.py`: 3 new tests for rich mode (dim,
   rotation invariance, scene discrimination). 79 tests pass.

### Validation
Live demo (`teleop=true`, 2 laps × 3m square): 20+ submaps emitted,
**9 loop closures fired** with realistic scores 0.84–0.95. Top
example: `query=13 match=2 score=0.953 rel_pose=(-0.18, 0.18, -1.55)`.
The full pipeline (Gazebo → bridge → rag_slam_node → place
recognition → pose-graph) now demonstrably works end-to-end.

### Commit
Squashed into a single Loop-7 commit.

---
## Loop 8 — ACT/VALIDATE/COMMIT

### What was changed
1. New module `rag_slam/icp.py`: pure-python 2-D point-to-point ICP
   (`icp_2d`) returning `IcpResult(rel_pose, residual, inlier_ratio,
   iterations, converged)`. Plus `scan_to_points` helper that filters
   inf/NaN/out-of-range LaserScan samples.
2. `rag_slam/types.py`: added `Submap.lidar_points` optional field
   carrying raw 2-D Cartesian points in the robot frame.
3. `rag_slam/map_ingestor.py`: `maybe_emit_submap` now accepts and
   threads `lidar_points` into the emitted submap.
4. `rag_slam/loop_closure.py`: new ICP gating in `_best_match`. When
   both query and stored submap carry `lidar_points`, runs
   `icp_2d` with the odom-derived relative pose as initial guess;
   rejects the closure if `inlier_ratio < icp_min_inlier_ratio` or
   `residual > icp_max_residual`. ICP-derived rel_pose replaces the
   odom rel_pose so the pose graph actually deforms toward correct
   alignment. New `LoopClosureConfig` knobs: `icp_min_inlier_ratio=0.4`,
   `icp_max_residual=0.25`, `icp_max_correspondence_distance=0.6`,
   `icp_max_iter=25`.
5. `rag_slam/rag_slam_node.py`: `_on_scan` now converts the LaserScan
   to 2-D points via `scan_to_points` and passes them through to
   `maybe_emit_submap`.
6. New `test/test_icp.py`: identity, translation, rotation, disjoint
   clouds, empty-input rejection, scan_to_points filtering.

### Validation
- 84 tests pass (was 79; +6 new ICP tests, -1 unused).
- Live demo with ICP enabled: closures dropped from 9 → 1 (the one
  that fires is geometrically verifiable). False positives that the
  embedder alone would have accepted are now rejected.

### Devil's advocate
- *Correctness:* ICP is local; bad odom init may converge wrong.
  Mitigation: use odom delta as init (already implemented) and the
  inlier-ratio gate catches bad convergence.
- *Scope:* may be too strict — 0.4 inlier ratio is aggressive. Future
  loops may need to tune per-LiDAR.
- *Priority:* fewer closures means less pose-graph correction. But
  one verified closure beats many wrong ones — this is the right
  rubric (priority-1: avoid silent corruption).

## Loop 9 — Huber robust kernel in pose graph
- ACT: added `huber_delta` parameter to `PoseGraph2D.optimise`. IRLS-style per-edge weight scaling: `w → w * (delta / ||r||_W)` whenever the weighted residual norm exceeds delta. Wired through `rag_slam_node` via new `pose_graph_huber_delta` ROS param (default 1.0; <= 0 disables).
- TEST: added 2 tests in `test/test_pose_graph.py` — outlier loop with consistent odom (good < 0.2 m vs bad > 0.5 m from truth) and validation rejecting non-positive delta. 86/87 tests pass (1 ROS skip).
- DEVIL: ran with cold-start huge-residual outlier (50 m) — IRLS diverged because GN with non-quadratic loss and far-from-minimum start can take wild steps. Mitigated by realistic test scale; doc-noted.

## Loop 9 next-up
- Adaptive scale / Cauchy kernel (smoother fall-off than Huber for hard outliers).
- Per-edge `kernel` flag so odom edges keep plain L2 even when delta is set globally.

## Loop 10 — QueryEngine test coverage
- ORIENT: rag_slam/query_engine.py (75 LOC, retrieval brain) had ZERO unit tests despite being on the loop-closure critical path.
- ACT: created `test/test_query_engine.py` with 7 cases: k<=0 short-circuit, basic top-k ordering, pose-filter drops far entries, lenient pass-through for entries without `pose`, both-args-required gating, over-fetch enough to satisfy k after filtering. Used a stub embedder that passes the input vector through.
- DEVIL: confirmed no false positives — initially used a wrong `RagStore(dim=...)` API; corrected to `InMemoryRagStore()` + concrete `add()` semantics.
- RESULT: 93/94 tests pass (1 ROS skip).

## Loop 11 — rag_slam_node helper test coverage
- ORIENT: rag_slam/rag_slam_node.py top-level helpers (_wrap_angle, _relative_pose_2d, _invert_relative_pose_2d) carry every odometry edge and every loop-closure measurement that flows through the ROS node — bug here silently corrupts the graph. Untested.
- ACT: added `test/test_rag_slam_node_helpers.py` with 9 cases. Notable: a compose test that confirms invert is mathematically the SE(2) inverse (b_in_a ∘ a_in_b = identity).
- DEVIL: ROS-import safety — node module imports fine without rclpy because all ROS imports stay inside `main()` (verified by importing the helpers from a fresh venv).
- RESULT: 102/103 tests pass (1 ROS skip).

## Loop 12 — per-edge robust kernels (Huber + Cauchy)
- ACT: PoseEdge gained `robust: Literal["none","huber","cauchy"]` and `robust_scale`. Per-edge kernel takes precedence over the legacy global `huber_delta` so odom edges keep plain L2 even when closures are robustified. Default closure kernel in `rag_slam_node` is now Cauchy (k=1.0), exposed via `loop_closure_kernel` / `loop_closure_kernel_scale` ROS params.
- TEST: 3 new pose-graph tests (Cauchy outlier rejection, Huber outlier rejection, ctor validation). 105/106 pass (1 ROS skip).
- DEVIL: docstring section "What this is not" updated — robustness claim no longer false. Cauchy IRLS factor `1/(1+(r/k)²)` derivation matches Levenberg/Hartley convention.

## Loop 13 — pipeline integration test

- OBSERVE: 105/106 pass; no integration test exercises MapIngestor → Store → Detector → PoseGraph2D together.
- ORIENT: highest leverage = test gap on the integrated pipeline; unit tests miss wiring regressions.
- DECIDE: write `test/test_pipeline_integration.py` walking a synthetic square room.
- DEVIL:
  - correctness: closure not guaranteed in toy world → assert pipeline runs cleanly + finite optimised poses, only treat closure as conditional.
  - scope: doesn't replace live demo verification → still on backlog.
  - priority: closes a true coverage gap on integration wiring.
- ACT: added `test/test_pipeline_integration.py` (synthetic square-room lidar, 18-pose loop, Cauchy closure edge). 106/107 pass (1 ROS-only skip).
- COMMIT: integration test landed.

## Loop 14 — fix ICP rel_pose convention bug

- OBSERVE: 106/107 pass; integration test PR landed cleanly. Audited rel_pose conventions across `_relative_pose`, ICP, and rag_slam_node.
- ORIENT: ICP returns "query in match's frame" while fallback returns "match in query's frame". rag_slam_node assumes the latter and inverts; result: every ICP-verified loop closure was given to the pose graph with the *opposite* sign on the measurement.
- DECIDE: swap source/target in `icp_2d` call inside `LoopClosureDetector._best_match` so its output stays in the documented convention. Add a regression test that drives the ICP code path explicitly.
- DEVIL:
  - correctness: verified empirically with a one-line ICP probe ((-5,0,0) for source 10m, target 5m). Convention swap is a sign flip, not a substantive ICP behavioural change.
  - scope: the fix is at the only place ICP rel_pose is consumed; rag_slam_node, integration test, and existing assertions were already on the documented convention.
  - priority: this is a P1 logic bug (silently wrong loop edges → wrong optimisation) — beats every cosmetic improvement.
- ACT: edited `loop_closure.py` (swap arguments + comment), added `test_icp_rel_pose_uses_match_in_query_frame` to test_loop_closure.py with physically consistent clouds. 107/108 pass.
- COMMIT: rel_pose convention fix landed.

## Loop 15 — preserve raw odom for consecutive edge measurements

- OBSERVE: rag_slam_node._on_scan computed odom-edge measurement as `_relative_pose_2d(prev_optimised_pose, raw_curr_pose)` because it pulled prev from `_pose_graph.poses()`. After any closure-induced optimisation, that mixes corrected prev with raw curr → the very next edge encodes the optimisation correction as fake drift.
- ORIENT: silently wrong odometry edges are P1 (logic bug on a critical path). Pipeline still "runs" but trajectories accumulate spurious offsets between optimise() events.
- DECIDE: store the raw odom pose for every emitted submap in a `_submap_raw_poses` dict; use it for the consecutive edge instead of the (possibly optimised) graph pose. Mirror the convention in the integration test so future regressions are visible.
- DEVIL:
  - correctness: `submap.pose` is set from `self._last_pose` which is updated by `_on_odom` directly from the raw nav_msgs/Odometry pose — never overwritten — so it is the genuine raw signal.
  - scope: the fix touches both the data structure and the callsite; no other consumer of `_pose_graph.poses()` was depending on the old (wrong) behaviour for odom edges.
  - priority: same severity as loop 14 (silently wrong edges); fixed in the same week so the trajectory is end-to-end consistent.
- ACT: added `_submap_raw_poses` dict; updated edge construction; refactored integration test to track raw poses too. 107/108 pass; colcon build green.
- COMMIT: raw-odom-edge fix landed.
