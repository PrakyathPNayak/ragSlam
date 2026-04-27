# Loop 8 seed

## Highest-leverage next problem
Closures fire but there is **no geometric verification** of matches.
`rag_slam/loop_closure.py:158` has a TODO:

    # TODO(loop-3): replace with feature-based verification (e.g.,
    # ICP on LiDAR submaps or RANSAC on visual correspondences)

Today a high cosine score is sufficient — that means a false positive
on a perceptually similar but geometrically different pose silently
corrupts the pose graph (priority-1 issue per the agent rubric).

The closures observed in the loop-7 validation run include
`query=12 match=2 score=0.857` and `query=10 match=5 score=0.904`
with `dxy` up to 3.3m — suspiciously generous. Without ICP the
relative-pose returned is just the odom delta between the two stored
poses, so closures don't actually correct drift, they only re-affirm
odom. The optimised path therefore looks identical to raw odom even
when many closures fire.

## Plan outline for Loop 8
1. Add a 2-D point-to-point ICP verifier that runs on the LiDAR
   submap clouds *before* a closure is accepted; rejects if final
   inlier ratio < threshold or residual > threshold.
2. Use the ICP solution as the published `rel_pose` so pose-graph
   actually deforms when an inconsistent loop closes.
3. Unit tests: synthetic two-scan ICP convergence; rejection on
   non-overlapping clouds.
4. Re-run the demo, expect fewer closures but with non-trivial path
   correction visible in `/rag_slam/optimised_path`.
