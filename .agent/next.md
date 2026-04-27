# Seed for loop 2

> Read this first. Then read `.agent/loop_log.md` and `.agent/bootstrap.md`.
> Then pick **exactly one** focus below. Do not try to do more than one in a
> single loop.

## Recommended focus for loop 2: "loop closure as a retrieval query"

This is the smallest change that turns the scaffold into something
demonstrably aligned with the project thesis ("SLAM as a DB query").

### Tasks

1. Define a `Submap` dataclass (timestamp, pose estimate, lidar features,
   optional image features) in `rag_slam/types.py`.
2. Extend `MapIngestor` to emit `Submap`s on a configurable cadence
   (every N odom messages or M meters traveled — pick one).
3. Implement `LoopClosureDetector` in `rag_slam/loop_closure.py`:
   - Embed the new submap.
   - Query `RagStore` for top-k nearest neighbors.
   - Reject candidates whose stored pose is within a "recent" window
     (avoid trivial self-match).
   - Geometric verification stub: pose-distance threshold for now, with a
     TODO for proper feature-based verification.
   - Return `LoopClosureCandidate(query_id, match_id, score, rel_pose)`.
4. Unit tests with synthetic submaps that loop back on themselves.
5. Update `rag_slam_node` to publish detected closures on
   `/rag_slam/loop_closures` (use `geometry_msgs/PoseStamped` to avoid a
   custom msg package for now).

### Out of scope for loop 2

- Real embedding model.
- Real vector-store backend (FAISS/etc.).
- Pose graph optimization — loop 3+.
- Gazebo integration testing — loop 3+.

## Alternative focuses (pick only if loop-2 author disagrees)

- **A: Hierarchical memory.** Add a 2-level (region/global) index to
  `RagStore`. Higher payoff long-term but no observable behavior change
  on its own; better as loop 4+.
- **B: Real embedding backend.** Wire `sentence-transformers` behind the
  `Embedder` interface, gated by a `pip install .[embeddings]` extra.
  Heavy dep; defer until there's something to embed end-to-end.
- **C: CI.** Add a GitHub Actions workflow running the existing unit tests
  on Python 3.10/3.11. Cheap and worth doing soon, but lower signal than
  the loop-closure task.

## Invariants to preserve

- The vector-store and embedder MUST stay behind their interfaces; do not
  let callers import a concrete backend directly.
- No new runtime deps without updating `pyproject.toml` AND `package.xml`.
- All new code must come with at least one unit test.
- `.agent/loop_log.md` must be appended (never overwritten) at the end of
  the loop.
