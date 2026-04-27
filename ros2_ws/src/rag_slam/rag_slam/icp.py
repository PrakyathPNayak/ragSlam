"""Tiny pure-python 2-D point-to-point ICP.

Used by :mod:`rag_slam.loop_closure` to *geometrically verify* a
candidate loop closure proposed by the embedder. The embedder gives a
similarity score; ICP gives a relative pose, a residual, and an inlier
ratio — three independent signals that together gate whether the
closure is allowed into the pose graph.

The implementation is intentionally dependency-free (no numpy, no
scipy) so the package keeps its pure-python import invariant. It is
fast enough for ~hundreds of points per submap, which is what a
single-revolution 2-D LiDAR scan produces.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

Point = tuple[float, float]


@dataclass(frozen=True)
class IcpResult:
    """Outcome of running 2-D ICP between two clouds.

    Attributes
    ----------
    rel_pose:
        Relative pose ``(dx, dy, dyaw)`` such that applying the
        transform to the *source* cloud aligns it with the *target*.
    residual:
        Mean Euclidean error (metres) of the inlier pairs at
        convergence. Lower is better; ``inf`` indicates no inliers.
    inlier_ratio:
        Fraction of source points whose nearest target point is
        within ``max_correspondence_distance``. ``[0, 1]``.
    iterations:
        How many ICP iterations executed (≤ ``max_iter``).
    converged:
        ``True`` if the per-iteration delta fell below tolerance.
    """

    rel_pose: tuple[float, float, float]
    residual: float
    inlier_ratio: float
    iterations: int
    converged: bool


def _apply(p: Point, dx: float, dy: float, c: float, s: float) -> Point:
    x, y = p
    return (c * x - s * y + dx, s * x + c * y + dy)


def _nearest(p: Point, target: Sequence[Point]) -> tuple[int, float]:
    best_i = -1
    best_d2 = float("inf")
    px, py = p
    for i, (tx, ty) in enumerate(target):
        d2 = (tx - px) * (tx - px) + (ty - py) * (ty - py)
        if d2 < best_d2:
            best_d2 = d2
            best_i = i
    return best_i, best_d2


def icp_2d(
    source: Iterable[Point],
    target: Iterable[Point],
    *,
    initial_guess: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_iter: int = 30,
    tolerance: float = 1e-4,
    max_correspondence_distance: float = 0.5,
) -> IcpResult:
    """Run 2-D point-to-point ICP from ``source`` onto ``target``.

    Returns an :class:`IcpResult` even when alignment is poor — the
    caller is expected to gate on ``residual`` / ``inlier_ratio``.

    Empty inputs raise ``ValueError`` rather than silently returning a
    degenerate identity pose.
    """

    src = [(float(x), float(y)) for x, y in source]
    tgt = [(float(x), float(y)) for x, y in target]
    if not src or not tgt:
        raise ValueError("icp_2d: source and target must be non-empty")

    dx, dy, dyaw = initial_guess
    max_d2 = max_correspondence_distance * max_correspondence_distance

    last_residual = float("inf")
    iterations = 0
    converged = False
    inlier_ratio = 0.0
    residual = float("inf")

    for it in range(max_iter):
        iterations = it + 1
        c, s = math.cos(dyaw), math.sin(dyaw)

        # Correspondence step.
        pairs: list[tuple[Point, Point]] = []
        for p in src:
            tp = _apply(p, dx, dy, c, s)
            j, d2 = _nearest(tp, tgt)
            if d2 <= max_d2:
                pairs.append((p, tgt[j]))

        if not pairs:
            # No overlap with current estimate — bail out, caller will
            # see inlier_ratio=0 and reject.
            inlier_ratio = 0.0
            residual = float("inf")
            break

        inlier_ratio = len(pairs) / len(src)

        # Closed-form least-squares for 2-D rigid alignment.
        n = len(pairs)
        sx = sum(p[0] for p, _ in pairs) / n
        sy = sum(p[1] for p, _ in pairs) / n
        tx = sum(q[0] for _, q in pairs) / n
        ty = sum(q[1] for _, q in pairs) / n

        sxy = 0.0
        sxx = 0.0
        for (px, py), (qx, qy) in pairs:
            dxs = px - sx
            dys = py - sy
            dxt = qx - tx
            dyt = qy - ty
            sxy += dxs * dyt - dys * dxt
            sxx += dxs * dxt + dys * dyt

        new_yaw = math.atan2(sxy, sxx) if (sxy or sxx) else 0.0
        nc, ns = math.cos(new_yaw), math.sin(new_yaw)
        new_dx = tx - (nc * sx - ns * sy)
        new_dy = ty - (ns * sx + nc * sy)

        # Convergence test before assigning so we measure real motion.
        delta = math.hypot(new_dx - dx, new_dy - dy) + abs(
            math.atan2(math.sin(new_yaw - dyaw), math.cos(new_yaw - dyaw))
        )
        dx, dy, dyaw = new_dx, new_dy, new_yaw

        # Recompute residual under the new transform.
        c, s = math.cos(dyaw), math.sin(dyaw)
        residual = 0.0
        for p, q in pairs:
            ax, ay = _apply(p, dx, dy, c, s)
            residual += math.hypot(ax - q[0], ay - q[1])
        residual /= n

        if delta < tolerance or abs(last_residual - residual) < tolerance:
            converged = True
            break
        last_residual = residual

    # Normalize yaw to (-pi, pi].
    yaw = math.atan2(math.sin(dyaw), math.cos(dyaw))
    return IcpResult(
        rel_pose=(dx, dy, yaw),
        residual=residual,
        inlier_ratio=inlier_ratio,
        iterations=iterations,
        converged=converged,
    )


def scan_to_points(
    ranges: Sequence[float],
    *,
    angle_min: float,
    angle_increment: float,
    range_min: float = 0.0,
    range_max: float = math.inf,
) -> list[Point]:
    """Convert a 1-D LiDAR range array into 2-D Cartesian points.

    Out-of-range / NaN / inf samples are dropped — ICP is
    correspondence-based and tolerates fewer points but not bogus
    points sitting at (0, 0).
    """

    pts: list[Point] = []
    for i, r in enumerate(ranges):
        rf = float(r)
        if not math.isfinite(rf):
            continue
        if rf < range_min or rf > range_max:
            continue
        a = angle_min + i * angle_increment
        pts.append((rf * math.cos(a), rf * math.sin(a)))
    return pts
