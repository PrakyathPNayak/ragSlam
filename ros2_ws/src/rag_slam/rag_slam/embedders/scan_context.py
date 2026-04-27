"""A Scan-Context-inspired rotation-invariant embedder for 2D LiDAR.

Background
----------

`Scan Context <https://github.com/irapkaist/scancontext>`_ (Kim & Kim,
IROS 2018) bins the points of a LiDAR sweep into a 2-D matrix indexed by
radial *ring* and azimuthal *sector*. The "ring key" — a fixed-length
1-D summary of the matrix taken **row-wise** — is then rotation-invariant
by construction: rotating the robot in place shifts the matrix's
*columns* (sectors), but each row's summary statistic is unchanged.

This module implements the same idea adapted to 2-D planar LiDAR (a
``sensor_msgs/LaserScan``-style array of ranges):

* The horizontal axis (sectors) is the beam azimuth — beams are assumed
  uniformly spaced over ``[0, 2π)``.
* The vertical axis (rings) is the radial range bucket.
* Each cell stores the **maximum range** of any beam whose endpoint
  falls into that cell.

The embedding returned to the rest of ragSlam is the row-wise L2 norm
of the matrix, L2-normalised. That is:

* a fixed-length vector (``num_rings`` floats),
* deterministic,
* rotation-invariant: a cyclic shift of the input ranges (= a yaw
  rotation of the robot) leaves the embedding unchanged up to
  floating-point round-off, and
* discriminative: scans with structurally different range distributions
  produce different ring keys.

This is **not** a learned embedding; it is a hand-crafted geometric
descriptor. It costs O(num_beams + num_rings × num_sectors) per call
and ships zero model weights, which is exactly what we need for the
loop-4 Gazebo smoke test (no model downloads, no GPU, runs in CI).

Limitations
~~~~~~~~~~~
* The ring key is invariant to translation only in the limit of an
  azimuthally-symmetric environment. For asymmetric scenes (e.g. a long
  corridor) translating ~1 m can change the ring key meaningfully —
  that is desired for *place recognition* (different positions →
  different descriptors) but means this embedder is not a magic bullet
  for relocalization across large translations.
* The string-input branch (used by :class:`~rag_slam.query_engine.QueryEngine`
  for textual queries) falls back to a BLAKE2b hash projection so the
  Embedder ABC's contract still holds; textual queries against a
  scan-context-only store will of course not produce semantically
  meaningful matches.
"""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

from rag_slam.embeddings import Embedder, _l2_normalize


class ScanContextEmbedder(Embedder):
    """Rotation-invariant geometric embedder for planar LiDAR.

    Parameters
    ----------
    num_rings:
        Number of radial bins. With ``feature_mode="ringkey"`` this is
        also the output embedding dimension; with ``feature_mode="rich"``
        the output dimension is ``4 * num_rings`` (four per-ring
        statistics are concatenated).
    num_sectors:
        Number of azimuthal bins. Does **not** affect the output
        dimensionality but does affect rotation-shift granularity.
    max_range:
        Beams with range strictly greater than this value are clipped to
        the outermost ring. Beams with non-finite or non-positive range
        are dropped (they typically encode "no return").
    feature_mode:
        ``"ringkey"`` (default, legacy): per-ring L2 norm only — identical
        to the original ScanContext ring key. Backwards-compatible with
        prior callers that assume ``dim == num_rings``.

        ``"rich"``: concatenates four rotation-invariant per-ring
        statistics — L2 norm, max cell, occupancy fraction, and mean of
        non-zero cells — for ``dim == 4 * num_rings``. Significantly
        more discriminative on geometrically symmetric environments
        (e.g. four landmarks at right angles around the robot) where
        the bare ring key collapses to score≈1.0 between distinct poses.
    """

    _MODES = ("ringkey", "rich")

    def __init__(
        self,
        num_rings: int = 20,
        num_sectors: int = 60,
        max_range: float = 80.0,
        feature_mode: str = "ringkey",
    ) -> None:
        if num_rings <= 0:
            raise ValueError("num_rings must be positive")
        if num_sectors <= 0:
            raise ValueError("num_sectors must be positive")
        if max_range <= 0.0:
            raise ValueError("max_range must be positive")
        if feature_mode not in self._MODES:
            raise ValueError(
                f"feature_mode must be one of {self._MODES}, got {feature_mode!r}"
            )
        self._num_rings = num_rings
        self._num_sectors = num_sectors
        self._max_range = max_range
        self._feature_mode = feature_mode
        self._features_per_ring = 1 if feature_mode == "ringkey" else 4

    @property
    def dim(self) -> int:
        return self._num_rings * self._features_per_ring

    @property
    def num_rings(self) -> int:
        return self._num_rings

    @property
    def num_sectors(self) -> int:
        return self._num_sectors

    @property
    def max_range(self) -> float:
        return self._max_range

    @property
    def feature_mode(self) -> str:
        return self._feature_mode

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, observation: Sequence[float] | str) -> list[float]:
        if isinstance(observation, str):
            return self._embed_text(observation)
        matrix = self._build_matrix(observation)
        if self._feature_mode == "ringkey":
            ring_key = [
                math.sqrt(sum(v * v for v in row)) for row in matrix
            ]
            return _l2_normalize(ring_key)
        # "rich" mode: per-ring [norm, max_cell, occupancy, mean_nonzero].
        # All four are functions of the row only, so they are invariant
        # under cyclic shifts of the input ranges (= yaw rotations of
        # the robot) — same property as the bare ring key, but with
        # enough discriminative power to separate symmetric scenes.
        n_sectors = float(self._num_sectors) if self._num_sectors else 1.0
        out: list[float] = []
        for row in matrix:
            sq = 0.0
            mx = 0.0
            nz = 0
            s = 0.0
            for v in row:
                if v > 0.0:
                    sq += v * v
                    s += v
                    nz += 1
                    if v > mx:
                        mx = v
            norm = math.sqrt(sq)
            occ = nz / n_sectors
            mean_nz = (s / nz) if nz else 0.0
            out.extend((norm, mx, occ, mean_nz))
        return _l2_normalize(out)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_matrix(self, ranges: Sequence[float]) -> list[list[float]]:
        """Bin ``ranges`` into a ``num_rings × num_sectors`` matrix.

        The j-th beam is treated as having azimuth ``2π·j/N`` so the
        sector index is ``floor(j / N · num_sectors)``. We deliberately
        use ``j`` instead of an explicit angle so a cyclic shift of the
        input array maps cleanly to a cyclic shift of the matrix's
        columns — which is exactly the property the row-wise summary
        relies on for rotation invariance.
        """
        matrix: list[list[float]] = [
            [0.0] * self._num_sectors for _ in range(self._num_rings)
        ]
        n = len(ranges)
        if n == 0:
            return matrix

        # Pre-compute scalars for the inner loop.
        scale_sector = self._num_sectors / float(n)
        scale_ring = self._num_rings / float(self._max_range)
        last_ring = self._num_rings - 1
        last_sector = self._num_sectors - 1

        for j, r in enumerate(ranges):
            # Drop NaN, ±inf, and non-positive returns. ``math.isfinite``
            # rejects both infinities and NaN; the ``r > 0.0`` check
            # rejects zero / negative ranges, which typically encode
            # "no return" in a ``LaserScan``.
            if not math.isfinite(r) or r <= 0.0:
                continue

            # Clip to max_range so out-of-range beams still contribute
            # to the outermost ring instead of being silently dropped —
            # they carry useful "the world is empty in this direction"
            # signal.
            r_clipped = r if r < self._max_range else self._max_range

            sector = int(j * scale_sector)
            if sector > last_sector:
                sector = last_sector
            ring = int(r_clipped * scale_ring)
            if ring > last_ring:
                ring = last_ring

            cell = matrix[ring][sector]
            if r_clipped > cell:
                matrix[ring][sector] = r_clipped

        return matrix

    def _embed_text(self, text: str) -> list[float]:
        """BLAKE2b fallback so textual queries still produce a vector.

        Mirrors :class:`~rag_slam.embeddings.HashProjectionEmbedder` so
        that swapping embedders does not break the
        :class:`~rag_slam.query_engine.QueryEngine` contract.
        """
        payload = text.encode("utf-8")
        out: list[float] = []
        for i in range(self.dim):
            h = hashlib.blake2b(
                payload, digest_size=8, salt=b"", person=b"sc_text_"
            )
            h.update(i.to_bytes(4, "big"))
            n = int.from_bytes(h.digest(), "big", signed=False)
            scaled = (n >> 11) / float(1 << 53)  # in [0, 1)
            out.append(scaled * 2.0 - 1.0)
        return _l2_normalize(out)
