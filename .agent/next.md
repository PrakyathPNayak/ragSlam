# Seed for loop 6

> Read this first. Then read `.agent/loop_log.md` (especially the Loop 5
> entry) and `.agent/bootstrap.md`. Then pick **exactly one** focus.

## Recommended focus for loop 6: robust kernels in the pose graph

After loop 5 the optimiser converges and the demo publishes
`/rag_slam/optimised_path`, but the optimiser is *unprotected against
bad data*. A single wrong loop closure — accepted by the detector
because it cleared `min_score` and the geometric gate but is in fact a
perceptual aliasing false positive — will pull the entire trajectory
toward the spurious match. This is the classic SLAM failure mode and is
the single biggest fragility in the current code.

Loop 6's job is to make the optimiser robust to outlier closures.

### Tasks

1. Add a robust kernel layer in `rag_slam/pose_graph.py`:
   - `Huber(delta)` and `Cauchy(c)` rho functions, applied per-edge.
   - The `optimise()` Gauss-Newton inner loop multiplies each edge's
     contribution by ``rho'(||r||)`` (Iteratively Reweighted Least
     Squares formulation; keep the closed-form Jacobians, just rescale
     the per-edge information).
   - New parameter on `add_edge`: `kernel: RobustKernel | None = None`.
     `None` keeps the loop-5 quadratic behaviour (= backward compat).
2. Wire it into `rag_slam_node`:
   - Loop edges get a Huber kernel by default; odometry edges stay
     quadratic (we trust odometry locally).
   - New ROS parameter `loop_edge_huber_delta` (default ~1.0 m,
     quadratic-to-linear transition). Setting it to a very large value
     reproduces loop-5 behaviour for backward compat.
3. Tests:
   - With one deliberate outlier closure (rel_pose far from truth) +
     a quadratic optimiser, the trajectory ends up wrong.
   - Same scenario with a Huber kernel: the trajectory stays close to
     ground truth (the outlier's residual saturates).
   - Pure inliers: Huber and quadratic give the same answer to within
     a tight tolerance.
4. Update README "Try it out" with the new parameter.

### Out of scope for loop 6

- Visual / CLIP embedders.
- Hierarchical memory (still loop 7+).
- 3-D pose graphs.
- A FAISS / Qdrant backend.
- Switchable Constraints / DCS — the literature's heavier robust
  variants. Huber is enough for one loop.
- A real `launch_testing` Gazebo harness — defer until CI has Gazebo.

## Alternative focuses (pick only if loop-6 author disagrees)

- **A: CI on Python 3.10/3.11.** Add `.github/workflows/python-tests.yml`
  running `unittest discover` on Linux. Cheap; could ship alongside
  loop 6.
- **B: Hierarchical memory.** Promote frequently-revisited submaps
  into a "stable map" tier, evict transient ones. Larger architectural
  change; needs a clear API on the store before it can land.
- **C: Full Scan-Context column-shift matching.** Replaces the cosine
  score on ring keys with proper Scan-Context distance (per-sector
  alignment search). Needs the Embedder ABC extended with a
  `score(a, b)` method or a separate `Scorer` ABC.

## Invariants to preserve (still)

- Vector store and embedder stay behind their ABCs; no concrete-backend
  imports outside the modules that define them.
- All new code carries at least one test.
- Pure-Python core MUST keep importing without ROS installed (test it
  with `python -c "import rag_slam, rag_slam.rag_slam_node,
  rag_slam.scripts.teleop_loop, rag_slam.embedders,
  rag_slam.pose_graph"` — all five must succeed).
- New runtime deps require updating both `pyproject.toml` and
  `package.xml`. We have not added numpy yet — keep it that way unless
  you genuinely need it (loop 6 does not).
- `.agent/loop_log.md` is append-only.
- `_build_embedder` must keep raising `ValueError` on unknown names.
- `PoseGraph2D` must keep gauge-fixing the *first inserted* node.
  Anything else would silently break the ROS-node wiring (which
  inserts the start pose first).

## Notes for loop 6

- The IRLS reweighting only changes how each edge's information is
  scaled per iteration. Specifically, the loop-5 line
  ``w = edge.information`` becomes
  ``w = edge.information * rho_prime(sqrt(r·r))``. The Hessian
  assembly and gauge fixing don't change.
- A useful default for Huber on loop edges: ``delta = 1.0`` metres in
  position (yaw residuals are small in radians anyway). Tune via the
  acceptance test.
- Robust kernels interact poorly with badly-scaled residuals. We
  currently use a scalar `information` weight per edge — this is fine
  for the loop-5 demo. If we ever introduce per-channel information,
  revisit how the kernel sees the residual norm.
- Don't change the public `add_edge` signature in a way that breaks
  existing callers; `kernel: RobustKernel | None = None` keeps loop 5
  call sites working.
- The detector's `score` field can be a useful prior for the kernel
  (low-score closures get a tighter Huber delta). Optional refinement;
  not required.
