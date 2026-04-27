# Seed for loop 4

> Read this first. Then read `.agent/loop_log.md` (especially the Loop 3
> entry) and `.agent/bootstrap.md`. Then pick **exactly one** focus.

## Recommended focus for loop 4: real perceptual embedder

After loop 3 the wiring runs end-to-end, but the default
`HashProjectionEmbedder` produces uncorrelated vectors for the same
place observed at slightly different yaws. The Gazebo demo therefore
**runs** but does not **work**: zero closures fire. Fixing this is the
highest-signal next step.

### Tasks

1. Add a new module `rag_slam/embedders/` with an
   `M2DP`-style or `ScanContext`-style geometric embedder for
   2D LiDAR scans (planar, rotation-invariant by construction). Keep
   the implementation NumPy-only — no torch, no model downloads.
2. Wire it behind the existing `Embedder` ABC. Choose by ROS parameter
   `embedder_type` in `rag_slam_node` (`"hash"` keeps the loop-3
   default for backward compat; `"scan_context"` selects the new one).
3. Unit tests with synthetic 2D scans:
   - Identical scans → cosine similarity ≈ 1.
   - Same scan rotated → cosine similarity ≈ 1 (this is the rotation
     invariance check; mandatory).
   - Random scans → cosine similarity << 1.
4. Re-record `test/test_loop_closure.py`'s synthetic A→B→C→D→A test to
   use raw scan rings instead of hand-crafted descriptors, and verify
   it still passes.
5. Update README "Try it out" to drop the no-closures caveat and to
   document `embedder_type`.

### Out of scope for loop 4

- Visual / CLIP / sentence-transformers embedders (loop 5+).
- Pose-graph optimisation that consumes accepted closures (loop 5+).
- Hierarchical memory.
- A FAISS / Qdrant backend.
- A real `launch_testing` harness that runs the node for 30 s — defer
  until CI has Gazebo available.

## Alternative focuses (pick only if loop-4 author disagrees)

- **A: CI on Python 3.10/3.11.** Add `.github/workflows/python-tests.yml`
  running `unittest discover` on Linux. Cheap; low risk; do this in
  parallel with loop 4 if there's spare time.
- **B: Pose-graph optimisation.** Consume `LoopClosureCandidate` into a
  small `g2o`/`gtsam`-style optimiser. Higher long-term value but
  pointless until closures actually fire — needs loop 4 first.
- **C: launch_testing harness.** Replace the env-gated stub in
  `test/test_integration_ros.py` with a real `launch_testing` test that
  brings up Gazebo for ~30 s. Requires CI with Gazebo, which we don't
  have today.

## Invariants to preserve (still)

- Vector store and embedder stay behind their ABCs; no concrete-backend
  imports outside the modules that define them.
- All new code carries at least one test.
- Pure-Python core MUST keep importing without ROS installed (test it
  with `python -c "import rag_slam, rag_slam.rag_slam_node,
  rag_slam.scripts.teleop_loop"` — all three must succeed).
- New runtime deps require updating both `pyproject.toml` and
  `package.xml`. NumPy is already an implicit dep but should be made
  explicit if loop 4 introduces it.
- `.agent/loop_log.md` is append-only.

## Notes for loop 4

- `LoopClosureDetector._descriptor_for(submap)` already concatenates
  `lidar_features` + optional `image_features` into one tuple before
  embedding. The new embedder should accept that tuple shape unchanged
  to avoid touching the detector.
- The `MapIngestor.maybe_emit_submap` API takes raw lidar features —
  the `rag_slam_node._on_scan` callback currently passes the raw range
  array. With Scan-Context-style embedders that's what you want; no
  preprocessing needed in the node.
- The opt-in integration test is the right place to add a "after N
  laps, ≥1 closure was published" assertion once the new embedder
  lands and the harness can drive Gazebo.
