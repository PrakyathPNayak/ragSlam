# Loop 7 seed

## Highest-leverage next problem
Loop closures never fire on a clean 2-lap drive in the demo world.
rag_store_size grows monotonically (15 → 33 across two runs) but
/rag_slam/loop_closures never publishes a single message and the
optimised_path never gets a non-trivial correction.

## Hypotheses to test in OBSERVE
1. The default scan_context embedder's similarity score for actual
   revisits in this synthetic world is below the
   `loop_closure_min_score=0.85` threshold.
2. `loop_closure_recent_window=5` rejects the candidate because the
   revisit is closer than 5 submaps away in id space.
3. `loop_closure_max_pose_distance=5.0` rejects because odom drifted
   by more than 5m (unlikely on a 3m square but worth checking).
4. The detector has a bug where match candidates are silently dropped.

## Plan outline
- Add (or check existing) instrumentation in
  `rag_slam.loop_closure.LoopClosureDetector.ingest_submap`: log
  top_k candidate scores and the reason any candidate is rejected
  (recent_window / pose_distance / score).
- Reproduce the demo run with a finer-grained teleop (smaller laps,
  more revisits) and capture the rejection reasons.
- Either (a) tune the demo's defaults so loop closures fire on the
  intended trajectory, or (b) fix a real correctness bug in the
  detector / embedder if the scores don't behave as designed.

## Constraints
- Must keep the pure-python import invariant (no ROS imports at
  module top level for any new code).
- Must keep all 76 tests green; add tests for any new behaviour.
- Append-only `.agent/loop_log.md`.
