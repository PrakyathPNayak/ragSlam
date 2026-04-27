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
