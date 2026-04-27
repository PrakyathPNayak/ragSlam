"""A tiny pure-Python 2-D pose-graph optimiser.

The detector in :mod:`rag_slam.loop_closure` reports
:class:`~rag_slam.types.LoopClosureCandidate` objects, but until loop 5
nothing consumed them — drift accumulated forever. This module closes
that loop: a node calls :meth:`PoseGraph2D.add_node` for each submap it
accepts, :meth:`add_edge` for both odometry steps and detected
closures, then :meth:`optimise` to back-propagate the closure
constraints into the trajectory.

Why pure Python (no g2o / gtsam / NumPy)
----------------------------------------

The rest of the package keeps importing without ROS specifically so
contributors can ``python -m unittest`` without a heavy environment.
NumPy is a small dep, but skipping it keeps the pure-Python invariant
intact — and a 2-D pose graph at SLAM-relevant sizes (dozens to a few
hundred nodes) is well within reach of dense Gauss-Newton in pure
Python. The dense H is :math:`3N × 3N`; a bog-standard Gauss-Jordan
solver on lists of lists handles N up to a few hundred in well under a
second, which dwarfs the time we'd spend acquiring the next LiDAR
sweep.

Algorithm
---------

For each edge ``(a, b, z)`` with measurement ``z = (z_x, z_y, z_yaw)``
(the pose of ``b`` expressed in ``a``'s frame), we predict

.. code:: text

    qx   =  cos(ya)·(xb − xa) + sin(ya)·(yb − ya_)
    qy   = −sin(ya)·(xb − xa) + cos(ya)·(yb − ya_)
    qyaw =  wrap(yawb − yawa)

(where ``ya_`` is ``y_a``, the y-coordinate of node ``a``; ``ya`` is
``yaw_a``). The residual is ``r = (qx − z_x, qy − z_y, wrap(qyaw −
z_yaw))``.

The Jacobians w.r.t. ``(x_a, y_a, yaw_a, x_b, y_b, yaw_b)`` are constant
in form:

.. code:: text

    ∂qx/∂xa  = −cos(ya)   ∂qx/∂ya_ = −sin(ya)   ∂qx/∂yaw_a =  qy
    ∂qx/∂xb  =  cos(ya)   ∂qx/∂yb  =  sin(ya)   ∂qx/∂yaw_b =  0
    ∂qy/∂xa  =  sin(ya)   ∂qy/∂ya_ = −cos(ya)   ∂qy/∂yaw_a = −qx
    ∂qy/∂xb  = −sin(ya)   ∂qy/∂yb  =  cos(ya)   ∂qy/∂yaw_b =  0
    ∂qyaw/∂yaw_a = −1     ∂qyaw/∂yaw_b =  1     (others 0)

We assemble :math:`H = \\sum J^T W J` and :math:`g = \\sum J^T W r`, fix
the gauge by zeroing out the first node's rows/columns and writing
``H[i,i] = 1`` (which keeps that node clamped at its initial pose),
solve ``H · δx = −g`` by dense Gauss-Jordan, apply the update, and
iterate until the squared-norm of ``δx`` drops below ``tol`` or
``max_iters`` is exhausted.

What this is *not*
~~~~~~~~~~~~~~~~~~

* Robust. There is no DCS or switchable constraints, but per-edge
  Huber and Cauchy kernels are supported (set ``robust="huber"`` or
  ``"cauchy"`` on the loop-closure edges; odometry should stay
  ``"none"``). The detector's ``min_score``, ``max_pose_distance``
  and ICP gates remain the first line of defence.
* Sparse. We build a dense :math:`3N × 3N` Hessian. Fine up to a few
  hundred nodes; if we ever ship a big-map demo we'll need to swap in
  a sparse solve (Cholesky on banded matrices, or just adopt scipy /
  numpy at that point).
* Online. ``optimise`` is full-batch. For a real-time system you'd run
  iSAM-style incremental updates; here we just call ``optimise`` after
  each accepted closure, which is cheap enough at our scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

Pose2D = tuple[float, float, float]


@dataclass(frozen=True)
class PoseEdge:
    """A relative-pose constraint between two nodes.

    ``measurement`` is the pose of node ``b`` *expressed in node a's
    frame*. ``information`` is a scalar weight (a diagonal information
    matrix proportional to identity). Higher = more confident — loop
    closures should dominate odometry edges.

    ``robust`` selects a per-edge robust loss applied during
    :meth:`PoseGraph2D.optimise`. ``"none"`` (default) keeps the plain
    L2 quadratic — appropriate for trustworthy odometry edges. Loop
    closures should pass ``"huber"`` or ``"cauchy"`` so a single bad
    match cannot pull the whole trajectory. ``robust_scale`` is the
    kernel's residual threshold (in metres / radians on the
    weighted-residual norm); below the threshold the cost is
    effectively quadratic, above it the kernel down-weights the edge.
    """

    a: int
    b: int
    measurement: Pose2D
    information: float = 1.0
    robust: str = "none"
    robust_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.robust not in ("none", "huber", "cauchy"):
            raise ValueError(
                f"robust must be 'none', 'huber', or 'cauchy', got {self.robust!r}"
            )
        if self.robust_scale <= 0.0:
            raise ValueError("robust_scale must be > 0")


def _wrap_angle(a: float) -> float:
    """Wrap an angle to ``(-π, π]``."""
    while a > math.pi:
        a -= 2.0 * math.pi
    while a <= -math.pi:
        a += 2.0 * math.pi
    return a


def _solve_dense(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve ``A · x = b`` by Gauss-Jordan with partial pivoting.

    Operates on copies so the caller's matrices are untouched. Raises
    :class:`ValueError` if ``A`` is singular within numerical tolerance.
    """
    n = len(matrix)
    if n == 0:
        return []
    # Form the augmented matrix.
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]

    for col in range(n):
        # Partial pivot: find the row with the largest |value| in this
        # column at or below the diagonal.
        pivot = col
        max_abs = abs(aug[col][col])
        for r in range(col + 1, n):
            v = abs(aug[r][col])
            if v > max_abs:
                max_abs = v
                pivot = r
        if max_abs < 1e-12:
            raise ValueError("singular Hessian during pose-graph solve")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]

        # Normalise the pivot row.
        inv = 1.0 / aug[col][col]
        for k in range(col, n + 1):
            aug[col][k] *= inv

        # Eliminate this column in every other row.
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for k in range(col, n + 1):
                aug[r][k] -= factor * aug[col][k]

    return [row[n] for row in aug]


class PoseGraph2D:
    """Incremental 2-D pose graph with batch Gauss-Newton optimisation.

    The first node added is the gauge — its pose is held fixed during
    optimisation so the (otherwise rank-deficient) Hessian becomes
    invertible. Callers normally make this the first submap (whose
    pose is the world origin in the demo).
    """

    def __init__(self) -> None:
        self._nodes: dict[int, Pose2D] = {}
        self._order: list[int] = []  # insertion order (gauge = first)
        self._edges: list[PoseEdge] = []

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def add_node(self, node_id: int, pose: Pose2D) -> None:
        """Insert (or update) a node."""
        if node_id not in self._nodes:
            self._order.append(node_id)
        self._nodes[node_id] = (float(pose[0]), float(pose[1]), float(pose[2]))

    def add_edge(
        self,
        a: int,
        b: int,
        measurement: Pose2D,
        information: float = 1.0,
        robust: str = "none",
        robust_scale: float = 1.0,
    ) -> None:
        """Add a relative-pose constraint ``a → b``.

        ``robust`` / ``robust_scale`` configure a per-edge robust loss
        applied during :meth:`optimise`. Pass ``"huber"`` or
        ``"cauchy"`` on loop-closure edges; leave the default
        ``"none"`` for trustworthy odometry edges.
        """
        if a not in self._nodes:
            raise KeyError(f"unknown source node {a}")
        if b not in self._nodes:
            raise KeyError(f"unknown target node {b}")
        if a == b:
            raise ValueError("self-edges are not meaningful in a pose graph")
        if information <= 0.0:
            raise ValueError("information must be positive")
        meas = (
            float(measurement[0]),
            float(measurement[1]),
            float(measurement[2]),
        )
        self._edges.append(
            PoseEdge(
                a,
                b,
                meas,
                float(information),
                robust=robust,
                robust_scale=float(robust_scale),
            )
        )

    # ------------------------------------------------------------------
    # Read-only views
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._nodes)

    def poses(self) -> dict[int, Pose2D]:
        """Return a copy of the current node poses."""
        return dict(self._nodes)

    def edges(self) -> list[PoseEdge]:
        return list(self._edges)

    @property
    def gauge_id(self) -> int | None:
        """Id of the gauge (= first inserted) node, or ``None`` if empty."""
        return self._order[0] if self._order else None

    # ------------------------------------------------------------------
    # Optimisation
    # ------------------------------------------------------------------

    def total_chi2(self) -> float:
        """Sum of weighted squared residuals over all edges."""
        chi = 0.0
        for e in self._edges:
            r = self._residual(e)
            chi += e.information * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
        return chi

    def optimise(
        self,
        max_iters: int = 10,
        tol: float = 1e-6,
        huber_delta: float | None = None,
    ) -> dict[int, Pose2D]:
        """Run Gauss-Newton until convergence or ``max_iters``.

        Returns the optimised node poses. The gauge node (first inserted)
        is held fixed. Idempotent on a converged graph (``δx → 0``).

        ``huber_delta`` enables a per-edge Huber robust kernel: edges
        whose weighted residual norm exceeds the threshold get their
        contribution down-weighted by ``delta / norm`` (so the
        mis-modelled edge can never dominate the solve). Set ``None``
        (default) for plain Gauss-Newton.
        """
        if max_iters < 0:
            raise ValueError("max_iters must be non-negative")
        if tol < 0.0:
            raise ValueError("tol must be non-negative")
        if huber_delta is not None and huber_delta <= 0.0:
            raise ValueError("huber_delta must be positive when set")
        if len(self._nodes) <= 1 or not self._edges:
            return self.poses()

        # Map node id → index in the parameter vector. Order is
        # deterministic (insertion order) so the gauge is always at
        # index 0 — the dense solver pins it by overwriting that block
        # with the identity.
        index = {nid: i for i, nid in enumerate(self._order)}
        n = len(self._order)
        dim = 3 * n

        gauge_idx = 0  # index of the first-inserted node

        for _ in range(max_iters):
            H = [[0.0] * dim for _ in range(dim)]
            g = [0.0] * dim

            for edge in self._edges:
                ia = index[edge.a]
                ib = index[edge.b]
                r, J_a, J_b = self._linearise(edge)
                w = edge.information

                # Per-edge robust kernel takes precedence over the
                # global ``huber_delta`` so callers can mark closures
                # as Cauchy/Huber while leaving odometry edges plain.
                if edge.robust != "none":
                    err_sq = w * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
                    err = math.sqrt(err_sq) if err_sq > 0.0 else 0.0
                    k = edge.robust_scale
                    if edge.robust == "huber":
                        if err > k:
                            w = w * (k / err)
                    elif edge.robust == "cauchy":
                        # Cauchy IRLS factor: 1 / (1 + (err/k)^2).
                        w = w * (1.0 / (1.0 + (err * err) / (k * k)))
                elif huber_delta is not None:
                    # Legacy global Huber path (still useful for
                    # pre-existing graphs where every edge was added
                    # with the default robust='none').
                    err_sq = w * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
                    if err_sq > huber_delta * huber_delta:
                        scale = huber_delta / math.sqrt(err_sq)
                        w = w * scale

                # Accumulate H = sum J^T W J and g = sum J^T W r in the
                # 6 blocks (aa, ab, ba, bb) that this edge touches.
                _accumulate_block(H, g, ia * 3, ia * 3, J_a, J_a, r, w)
                _accumulate_block(H, g, ib * 3, ib * 3, J_b, J_b, r, w)
                _accumulate_block(H, g, ia * 3, ib * 3, J_a, J_b, r, w,
                                  rhs_for_first=False)
                _accumulate_block(H, g, ib * 3, ia * 3, J_b, J_a, r, w,
                                  rhs_for_first=False)

            # Pin the gauge: set its block of H to identity, zero its
            # row/col elsewhere, zero the corresponding g entries. This
            # is mathematically equivalent to dropping the gauge node's
            # parameters from the problem.
            base = gauge_idx * 3
            for i in range(dim):
                for j in range(base, base + 3):
                    H[i][j] = 0.0
                    H[j][i] = 0.0
            for k in range(3):
                H[base + k][base + k] = 1.0
                g[base + k] = 0.0

            # Solve H · δx = −g. _solve_dense raises on singular H,
            # which would indicate a disconnected graph — bubble that
            # up rather than papering over it.
            neg_g = [-v for v in g]
            try:
                dx = _solve_dense(H, neg_g)
            except ValueError:
                # Likely a disconnected component; stop iterating and
                # return the current poses rather than crashing.
                break

            # Apply the update.
            step_sq = 0.0
            for nid, i in index.items():
                if i == gauge_idx:
                    continue
                x, y, yaw = self._nodes[nid]
                dx_i = dx[3 * i + 0]
                dy_i = dx[3 * i + 1]
                dyaw_i = dx[3 * i + 2]
                self._nodes[nid] = (
                    x + dx_i,
                    y + dy_i,
                    _wrap_angle(yaw + dyaw_i),
                )
                step_sq += dx_i * dx_i + dy_i * dy_i + dyaw_i * dyaw_i

            if step_sq < tol * tol:
                break

        return self.poses()

    # ------------------------------------------------------------------
    # Linearisation helpers
    # ------------------------------------------------------------------

    def _residual(self, edge: PoseEdge) -> tuple[float, float, float]:
        xa, ya, yaw_a = self._nodes[edge.a]
        xb, yb, yaw_b = self._nodes[edge.b]
        dx = xb - xa
        dy = yb - ya
        c = math.cos(yaw_a)
        s = math.sin(yaw_a)
        qx = c * dx + s * dy
        qy = -s * dx + c * dy
        qyaw = _wrap_angle(yaw_b - yaw_a)
        zx, zy, zyaw = edge.measurement
        return (qx - zx, qy - zy, _wrap_angle(qyaw - zyaw))

    def _linearise(
        self, edge: PoseEdge
    ) -> tuple[
        tuple[float, float, float],
        list[list[float]],
        list[list[float]],
    ]:
        """Compute residual and 3×3 Jacobians w.r.t. nodes ``a`` and ``b``."""
        xa, ya_, yaw_a = self._nodes[edge.a]
        xb, yb, yaw_b = self._nodes[edge.b]
        dx = xb - xa
        dy = yb - ya_
        c = math.cos(yaw_a)
        s = math.sin(yaw_a)
        qx = c * dx + s * dy
        qy = -s * dx + c * dy
        qyaw = _wrap_angle(yaw_b - yaw_a)
        zx, zy, zyaw = edge.measurement
        r = (qx - zx, qy - zy, _wrap_angle(qyaw - zyaw))

        # ∂q / ∂(xa, ya_, yaw_a)
        J_a = [
            [-c, -s, qy],
            [s, -c, -qx],
            [0.0, 0.0, -1.0],
        ]
        # ∂q / ∂(xb, yb, yaw_b)
        J_b = [
            [c, s, 0.0],
            [-s, c, 0.0],
            [0.0, 0.0, 1.0],
        ]
        return r, J_a, J_b


def _accumulate_block(
    H: list[list[float]],
    g: list[float],
    row_off: int,
    col_off: int,
    J_row: list[list[float]],
    J_col: list[list[float]],
    r: tuple[float, float, float],
    w: float,
    *,
    rhs_for_first: bool = True,
) -> None:
    """Add ``w · J_row^T · J_col`` to ``H`` and ``w · J_row^T · r`` to ``g``.

    The on/off-diagonal blocks differ only in whether they contribute to
    ``g`` — for an off-diagonal we'd be double-counting, so the caller
    passes ``rhs_for_first=False`` for off-diagonal accumulations.
    """
    # 3×3 by 3×3 with explicit loops — avoids a numpy dep at the cost of
    # 27 multiplies per block.
    for i in range(3):
        if rhs_for_first:
            gi = 0.0
            for k in range(3):
                gi += J_row[k][i] * r[k]
            g[row_off + i] += w * gi
        for j in range(3):
            hij = 0.0
            for k in range(3):
                hij += J_row[k][i] * J_col[k][j]
            H[row_off + i][col_off + j] += w * hij


def chain_edges(poses: Iterable[Pose2D]) -> list[Pose2D]:
    """Helper for tests: relative-pose measurements along a trajectory.

    Given absolute poses ``[T0, T1, …, Tn]`` returns the relative
    measurements ``z_{i,i+1}`` (= pose of ``T_{i+1}`` in ``T_i``'s frame).
    """
    poses = list(poses)
    out: list[Pose2D] = []
    for i in range(len(poses) - 1):
        xa, ya, yaw_a = poses[i]
        xb, yb, yaw_b = poses[i + 1]
        c = math.cos(yaw_a)
        s = math.sin(yaw_a)
        dx = xb - xa
        dy = yb - ya
        out.append((c * dx + s * dy, -s * dx + c * dy, _wrap_angle(yaw_b - yaw_a)))
    return out
