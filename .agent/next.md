# Seed for loop 5

> Read this first. Then read `.agent/loop_log.md` (especially the Loop 4
> entry) and `.agent/bootstrap.md`. Then pick **exactly one** focus.

## Recommended focus for loop 5: pose-graph optimisation

After loop 4 the detector reliably reports loop-closure candidates
(rotation-invariant ring keys, ScanContext default, +18 tests pinning
the contract). The candidates currently go nowhere — they're published
on `/rag_slam/loop_closures` and forgotten. A SLAM system that detects
closures but never *uses* them isn't actually correcting drift.

Loop 5's job is to consume those candidates into a 2-D pose graph and
publish the optimised trajectory.

### Tasks

1. Add `rag_slam/pose_graph.py` with a small Gauss-Newton optimiser:
   - `add_node(id, pose)` / `add_edge(a, b, rel_pose, info)`
   - `optimise(max_iters=10) -> dict[id, pose]`
   - Pure Python (no g2o/gtsam dep). Numpy is OK now if needed —
     declare it explicitly in `pyproject.toml` *and* `package.xml`.
2. Wire it into `rag_slam_node`:
   - Every accepted submap → `add_node`.
   - Consecutive submaps → `add_edge` (odometry edge, low info weight).
   - Each `LoopClosureCandidate` → `add_edge` (loop edge, high info
     weight) and trigger an optimisation step.
3. Publish the optimised trajectory on `/rag_slam/optimised_path`
   (`nav_msgs/Path`).
4. Unit tests:
   - Two-node toy graph with a known closure → optimiser converges to
     the closed-loop pose.
   - Square trajectory with deliberate drift on the last edge + one
     closure → optimised poses snap back near ground truth.
5. Update README "Try it out" with the new `/rag_slam/optimised_path`
   topic.

### Out of scope for loop 5

- Visual / CLIP embedders (loop 6+).
- Hierarchical memory (loop 6+).
- 3-D pose graphs (we're 2-D throughout the codebase).
- A FAISS / Qdrant backend.
- A real `launch_testing` harness — defer until CI has Gazebo.

## Alternative focuses (pick only if loop-5 author disagrees)

- **A: CI on Python 3.10/3.11.** Add `.github/workflows/python-tests.yml`
  running `unittest discover` on Linux. Cheap; could ship alongside
  loop 5 with no conflict.
- **B: Full Scan-Context column-shift matching.** Replace the cosine
  score on ring keys with the proper Scan-Context distance (per-sector
  alignment search). Higher precision; requires extending the
  `Embedder` ABC with a `score(a, b)` API or splitting "embedder" from
  "scorer".
- **C: Learned embedder.** Sentence-transformers for textual queries
  via `QueryEngine`. Adds a heavy optional dep — wrap in `extras_require`.

## Invariants to preserve (still)

- Vector store and embedder stay behind their ABCs; no concrete-backend
  imports outside the modules that define them.
- All new code carries at least one test.
- Pure-Python core MUST keep importing without ROS installed (test it
  with `python -c "import rag_slam, rag_slam.rag_slam_node,
  rag_slam.scripts.teleop_loop, rag_slam.embedders"` — all four must
  succeed).
- New runtime deps require updating both `pyproject.toml` and
  `package.xml`.
- `.agent/loop_log.md` is append-only.
- `_build_embedder` must keep raising `ValueError` on unknown names —
  silent fall-through hides launch-file typos.

## Notes for loop 5

- `LoopClosureCandidate` already carries `query_id`, `match_id`,
  `score`, and `rel_pose` — exactly the fields a pose-graph edge
  needs. Information matrix can be derived from `score` (e.g.
  `info ~ score² · I_3`).
- The store records each submap's pose as metadata. For optimisation
  we'll need to *update* those poses post-optimisation; consider
  whether to mutate `MemoryEntry.metadata` in place or to keep the
  pose graph as the source of truth and the store as a cache.
- The current `recent_window` filter inside `LoopClosureDetector`
  means consecutive submaps never match each other via the closure
  channel; odometry edges therefore must be added through a different
  code path (the node itself, on submap ingest).
- `ScanContextEmbedder` is rotation-invariant but **not**
  translation-tolerant — small lateral offsets at the same place still
  yield slightly different ring keys. That's OK for closures (the
  pose-distance gate already screens translations) but means loop 5's
  toy test should not assume embeddings are identical for
  near-but-not-exact revisits.
