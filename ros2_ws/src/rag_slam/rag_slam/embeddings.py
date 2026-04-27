"""Embedding interfaces and a deterministic, dependency-free default.

The default :class:`HashProjectionEmbedder` is intentionally cheap and
offline so unit tests, CI, and bootstrap demos never need to download a
model. Real embedding backends (sentence-transformers, CLIP, etc.)
should subclass :class:`Embedder` and live alongside it.
"""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from typing import Iterable, Sequence


class Embedder(ABC):
    """Maps an observation to a fixed-dimension unit vector.

    Implementations must be deterministic given the same input so that
    the RAG store's similarity scores are reproducible.
    """

    @property
    @abstractmethod
    def dim(self) -> int:
        """Embedding dimensionality."""

    @abstractmethod
    def embed(self, observation: Sequence[float] | str) -> list[float]:
        """Return a unit-norm embedding of ``observation``.

        ``observation`` may be a sequence of floats (e.g., a ranges
        vector from a LaserScan) or a string (e.g., a textual descriptor).
        """


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        # Avoid NaNs; an all-zero embedding stays all-zero.
        return vec
    return [x / norm for x in vec]


class HashProjectionEmbedder(Embedder):
    """Deterministic embedder that requires no model download.

    Uses BLAKE2b as a pseudo-random projection: each output dimension is
    seeded by the byte representation of ``(observation, dim_index)`` and
    the resulting bytes are interpreted as a signed value in ``[-1, 1]``.
    The vector is then L2-normalized.

    This is **not** a semantically meaningful embedding. It exists so the
    rest of the system can be developed and tested before a real model is
    wired in. Two equal observations will produce identical vectors;
    different observations will produce decorrelated vectors.
    """

    def __init__(self, dim: int = 64) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    @staticmethod
    def _to_bytes(observation: Sequence[float] | str) -> bytes:
        if isinstance(observation, str):
            return observation.encode("utf-8")
        # Quantize floats to a stable bytes form so floating-point noise
        # below the quantum doesn't change the embedding.
        return b"|".join(f"{x:.6g}".encode("ascii") for x in observation)

    def embed(self, observation: Sequence[float] | str) -> list[float]:
        payload = self._to_bytes(observation)
        out: list[float] = []
        for i in range(self._dim):
            h = hashlib.blake2b(payload, digest_size=8, salt=b"", person=b"ragslam_")
            h.update(i.to_bytes(4, "big"))
            # Map 8 bytes to a signed value in [-1, 1].
            n = int.from_bytes(h.digest(), "big", signed=False)
            # Use the top 53 bits to fit in a float without losing range.
            scaled = (n >> 11) / float(1 << 53)  # in [0, 1)
            out.append(scaled * 2.0 - 1.0)
        return _l2_normalize(out)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity for two equal-length sequences.

    Inputs are not required to be normalized. Returns 0.0 if either input
    has zero norm.
    """

    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def batch_embed(embedder: Embedder, observations: Iterable[Sequence[float] | str]) -> list[list[float]]:
    """Convenience helper — embed a batch sequentially."""
    return [embedder.embed(o) for o in observations]
