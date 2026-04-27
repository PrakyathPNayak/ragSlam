"""Tests for :mod:`rag_slam.pose_graph`.

The acceptance criteria from the loop-5 seed:

* Two-node toy graph with a known closure → optimiser converges to the
  closed-loop pose.
* Square trajectory with deliberate drift on the last edge + one
  closure → optimised poses snap back near ground truth.

Plus a handful of safety/regression tests around the graph API.
"""

from __future__ import annotations

import math
import unittest

from rag_slam.pose_graph import (
    PoseEdge,
    PoseGraph2D,
    chain_edges,
)


def _pose_close(a, b, tol=1e-4) -> bool:
    return (
        abs(a[0] - b[0]) < tol
        and abs(a[1] - b[1]) < tol
        and abs(((a[2] - b[2] + math.pi) % (2 * math.pi)) - math.pi) < tol
    )


class PoseGraphAPITests(unittest.TestCase):
    def test_empty_graph_optimise_is_noop(self) -> None:
        pg = PoseGraph2D()
        self.assertEqual(pg.optimise(), {})
        self.assertEqual(len(pg), 0)
        self.assertIsNone(pg.gauge_id)

    def test_single_node_optimise_is_noop(self) -> None:
        pg = PoseGraph2D()
        pg.add_node(0, (1.0, 2.0, 0.5))
        out = pg.optimise()
        self.assertEqual(out, {0: (1.0, 2.0, 0.5)})
        self.assertEqual(pg.gauge_id, 0)

    def test_add_edge_validates_nodes(self) -> None:
        pg = PoseGraph2D()
        pg.add_node(0, (0.0, 0.0, 0.0))
        with self.assertRaises(KeyError):
            pg.add_edge(0, 99, (1.0, 0.0, 0.0))
        with self.assertRaises(KeyError):
            pg.add_edge(99, 0, (1.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            pg.add_edge(0, 0, (0.0, 0.0, 0.0))
        pg.add_node(1, (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            pg.add_edge(0, 1, (0.0, 0.0, 0.0), information=0.0)
        with self.assertRaises(ValueError):
            pg.add_edge(0, 1, (0.0, 0.0, 0.0), information=-1.0)

    def test_add_node_updates_existing(self) -> None:
        pg = PoseGraph2D()
        pg.add_node(0, (0.0, 0.0, 0.0))
        pg.add_node(0, (5.0, 5.0, 1.0))  # update
        self.assertEqual(pg.poses()[0], (5.0, 5.0, 1.0))
        # Insertion order should not have changed.
        self.assertEqual(pg.gauge_id, 0)


class PoseGraphConvergenceTests(unittest.TestCase):
    def test_two_nodes_already_consistent_no_change(self) -> None:
        """If poses already satisfy the edge, optimisation must be a no-op."""
        pg = PoseGraph2D()
        pg.add_node(0, (0.0, 0.0, 0.0))
        pg.add_node(1, (1.0, 0.0, 0.0))
        pg.add_edge(0, 1, (1.0, 0.0, 0.0))
        before = pg.poses()
        after = pg.optimise()
        for nid in before:
            self.assertTrue(_pose_close(before[nid], after[nid]))
        # chi² should be ~0.
        self.assertLess(pg.total_chi2(), 1e-12)

    def test_two_node_closure_converges(self) -> None:
        """Bad initial guess + correct edge → solver moves node 1 to (1,0,0)."""
        pg = PoseGraph2D()
        pg.add_node(0, (0.0, 0.0, 0.0))
        pg.add_node(1, (5.0, 3.0, 0.7))  # deliberately wrong
        pg.add_edge(0, 1, (1.0, 0.0, 0.0))
        pg.optimise(max_iters=20)
        self.assertTrue(_pose_close(pg.poses()[1], (1.0, 0.0, 0.0)))
        self.assertLess(pg.total_chi2(), 1e-10)

    def test_gauge_node_is_pinned(self) -> None:
        """The first-inserted node must not move during optimisation."""
        pg = PoseGraph2D()
        pg.add_node(7, (3.0, -2.0, 0.4))   # gauge
        pg.add_node(8, (10.0, 10.0, 0.0))
        pg.add_edge(7, 8, (1.0, 0.0, 0.0))
        pg.optimise(max_iters=20)
        self.assertTrue(_pose_close(pg.poses()[7], (3.0, -2.0, 0.4)))
        self.assertEqual(pg.gauge_id, 7)

    def test_chain_edges_round_trip(self) -> None:
        truth = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, math.pi / 2.0),
            (0.0, 1.0, math.pi),
        ]
        edges = chain_edges(truth)
        self.assertEqual(len(edges), 3)
        # Reconstruct: feed truth + edges into a graph; optimisation
        # should leave them where they are.
        pg = PoseGraph2D()
        for i, p in enumerate(truth):
            pg.add_node(i, p)
        for i, z in enumerate(edges):
            pg.add_edge(i, i + 1, z)
        pg.optimise()
        for i, p in enumerate(truth):
            self.assertTrue(_pose_close(pg.poses()[i], p))

    def test_square_trajectory_with_drift_and_closure(self) -> None:
        """Loop-5 acceptance criterion.

        Build a 5-node square trajectory (returns to the origin),
        compute *correct* edge measurements from the ground truth, then
        seed the graph with **drifted** initial node poses (each odom
        edge accumulates a small error). Add a single high-weight loop
        closure between node 0 and node 4 (= the same place). After
        optimisation the trajectory should snap back close to ground
        truth.
        """
        truth = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, math.pi / 2.0),
            (1.0, 1.0, math.pi),
            (0.0, 1.0, -math.pi / 2.0),
            (0.0, 0.0, 0.0),  # closes the square
        ]
        odom_measurements = chain_edges(truth)
        # The loop closure says node 4 coincides with node 0.
        loop_measurement = (0.0, 0.0, 0.0)

        # Drift: integrate odometry from node 0 with an artificial
        # additive yaw error per step. Mostly harmless on the first
        # nodes but the last node ends up far from the start.
        drift_per_step = 0.05  # rad
        drifted = [truth[0]]
        for i, z in enumerate(odom_measurements):
            xa, ya, yaw_a = drifted[-1]
            zx, zy, zyaw = z
            yaw_a_corrupt = yaw_a  # we do NOT corrupt yaw_a's stored value …
            c = math.cos(yaw_a_corrupt)
            s = math.sin(yaw_a_corrupt)
            xb = xa + c * zx - s * zy
            yb = ya + s * zx + c * zy
            # … but we DO inject a yaw error before composing the next
            # step, simulating a gyro bias.
            yaw_b = yaw_a + zyaw + drift_per_step * (i + 1)
            drifted.append(
                (xb, yb, ((yaw_b + math.pi) % (2 * math.pi)) - math.pi)
            )

        # Sanity: the drifted final pose is materially off from truth.
        self.assertGreater(
            math.hypot(
                drifted[-1][0] - truth[-1][0],
                drifted[-1][1] - truth[-1][1],
            ),
            0.05,
        )

        pg = PoseGraph2D()
        for i, p in enumerate(drifted):
            pg.add_node(i, p)
        for i, z in enumerate(odom_measurements):
            pg.add_edge(i, i + 1, z, information=1.0)
        # High-weight loop closure between node 0 and node 4.
        pg.add_edge(0, 4, loop_measurement, information=100.0)

        chi_before = pg.total_chi2()
        pg.optimise(max_iters=30)
        chi_after = pg.total_chi2()

        # χ² strictly decreased.
        self.assertLess(chi_after, chi_before)
        # The last node, which carried all the drift, should now be
        # very close to ground truth — that's exactly what the closure
        # pulls back.
        last = pg.poses()[4]
        self.assertLess(math.hypot(last[0], last[1]), 0.05)
        # The intermediate nodes, while not perfectly recovered (we
        # have only one closure to constrain a 5-node ring), should
        # have moved noticeably toward the ground truth too.
        mid = pg.poses()[2]
        # Truth has node 2 at (1, 1). The drifted seed had it ~0.05 off
        # in yaw — the position drift accumulates from there. After
        # optimisation the position error must be smaller than the
        # drifted seed's error.
        drifted_err = math.hypot(drifted[2][0] - 1.0, drifted[2][1] - 1.0)
        opt_err = math.hypot(mid[0] - 1.0, mid[1] - 1.0)
        self.assertLessEqual(opt_err, drifted_err + 1e-6)

    def test_idempotent_on_converged_graph(self) -> None:
        pg = PoseGraph2D()
        pg.add_node(0, (0.0, 0.0, 0.0))
        pg.add_node(1, (1.0, 0.0, 0.0))
        pg.add_edge(0, 1, (1.0, 0.0, 0.0))
        pg.optimise(max_iters=20)
        first = pg.poses()
        pg.optimise(max_iters=20)
        second = pg.poses()
        for nid in first:
            self.assertTrue(_pose_close(first[nid], second[nid]))

    def test_huber_kernel_rejects_outlier_loop(self) -> None:
        # Three nodes in a line; two consistent odom edges plus one
        # outlier loop edge that should be down-weighted by the kernel.
        def _build() -> PoseGraph2D:
            pg = PoseGraph2D()
            pg.add_node(0, (0.0, 0.0, 0.0))
            pg.add_node(1, (1.0, 0.0, 0.0))
            pg.add_node(2, (2.0, 0.0, 0.0))
            pg.add_edge(0, 1, (1.0, 0.0, 0.0), information=10.0)
            pg.add_edge(1, 2, (1.0, 0.0, 0.0), information=10.0)
            # Outlier loop: claims 2 sits at (-3, 3) wrt 0.
            pg.add_edge(0, 2, (-3.0, 3.0, 0.0), information=1.0)
            return pg

        pg_bad = _build()
        pg_bad.optimise(max_iters=50)
        bad = pg_bad.poses()[2]

        pg_good = _build()
        pg_good.optimise(max_iters=50, huber_delta=0.3)
        good = pg_good.poses()[2]

        true_dist_bad = math.hypot(bad[0] - 2.0, bad[1])
        true_dist_good = math.hypot(good[0] - 2.0, good[1])
        # Huber-protected solution should be much closer to the true
        # pose (2, 0) than the unprotected one.
        self.assertLess(true_dist_good, 0.2)
        self.assertGreater(true_dist_bad, 0.5)

    def test_huber_delta_rejects_non_positive(self) -> None:
        pg = PoseGraph2D()
        pg.add_node(0, (0.0, 0.0, 0.0))
        pg.add_node(1, (1.0, 0.0, 0.0))
        pg.add_edge(0, 1, (1.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            pg.optimise(huber_delta=0.0)
        with self.assertRaises(ValueError):
            pg.optimise(huber_delta=-1.0)

    def test_per_edge_cauchy_kernel_rejects_outlier(self) -> None:
        # Same setup as the Huber test but the kernel is configured
        # per-edge: only the closure edge is robustified.
        def _build() -> PoseGraph2D:
            pg = PoseGraph2D()
            pg.add_node(0, (0.0, 0.0, 0.0))
            pg.add_node(1, (1.0, 0.0, 0.0))
            pg.add_node(2, (2.0, 0.0, 0.0))
            pg.add_edge(0, 1, (1.0, 0.0, 0.0), information=10.0)
            pg.add_edge(1, 2, (1.0, 0.0, 0.0), information=10.0)
            pg.add_edge(
                0, 2, (-3.0, 3.0, 0.0),
                information=1.0,
                robust="cauchy",
                robust_scale=0.3,
            )
            return pg

        pg = _build()
        pg.optimise(max_iters=50)
        node2 = pg.poses()[2]
        true_dist = math.hypot(node2[0] - 2.0, node2[1])
        self.assertLess(true_dist, 0.2)

    def test_per_edge_huber_kernel(self) -> None:
        def _build() -> PoseGraph2D:
            pg = PoseGraph2D()
            pg.add_node(0, (0.0, 0.0, 0.0))
            pg.add_node(1, (1.0, 0.0, 0.0))
            pg.add_node(2, (2.0, 0.0, 0.0))
            pg.add_edge(0, 1, (1.0, 0.0, 0.0), information=10.0)
            pg.add_edge(1, 2, (1.0, 0.0, 0.0), information=10.0)
            pg.add_edge(
                0, 2, (-3.0, 3.0, 0.0),
                information=1.0,
                robust="huber",
                robust_scale=0.3,
            )
            return pg

        pg = _build()
        pg.optimise(max_iters=50)
        node2 = pg.poses()[2]
        true_dist = math.hypot(node2[0] - 2.0, node2[1])
        self.assertLess(true_dist, 0.5)

    def test_per_edge_kernel_validates_inputs(self) -> None:
        pg = PoseGraph2D()
        pg.add_node(0, (0.0, 0.0, 0.0))
        pg.add_node(1, (1.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            pg.add_edge(0, 1, (1.0, 0.0, 0.0), robust="bogus")
        with self.assertRaises(ValueError):
            pg.add_edge(0, 1, (1.0, 0.0, 0.0), robust="huber", robust_scale=0.0)


class PoseEdgeTests(unittest.TestCase):
    def test_pose_edge_is_immutable(self) -> None:
        e = PoseEdge(a=0, b=1, measurement=(1.0, 0.0, 0.0), information=2.0)
        with self.assertRaises(Exception):  # frozen dataclass
            e.a = 99  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
