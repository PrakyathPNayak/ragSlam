"""Pluggable perceptual embedders.

The :class:`~rag_slam.embeddings.Embedder` ABC and the bootstrap
:class:`~rag_slam.embeddings.HashProjectionEmbedder` live in
:mod:`rag_slam.embeddings` (kept there for backward compatibility with
loops 1–3). This package adds *real* perceptual embedders that produce
meaningful similarity on actual sensor data.
"""

from rag_slam.embedders.scan_context import ScanContextEmbedder

__all__ = ["ScanContextEmbedder"]
