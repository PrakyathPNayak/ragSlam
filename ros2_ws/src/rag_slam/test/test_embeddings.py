"""Unit tests for the embedding layer."""

from __future__ import annotations

import math
import unittest

from rag_slam.embeddings import HashProjectionEmbedder, cosine_similarity


class HashProjectionEmbedderTests(unittest.TestCase):
    def test_dim_is_respected(self) -> None:
        emb = HashProjectionEmbedder(dim=32)
        v = emb.embed("hello")
        self.assertEqual(len(v), 32)

    def test_output_is_unit_norm(self) -> None:
        emb = HashProjectionEmbedder(dim=64)
        v = emb.embed([1.0, 2.0, 3.0, 4.0])
        norm = math.sqrt(sum(x * x for x in v))
        self.assertAlmostEqual(norm, 1.0, places=6)

    def test_deterministic(self) -> None:
        emb = HashProjectionEmbedder(dim=16)
        a = emb.embed("place-A")
        b = emb.embed("place-A")
        self.assertEqual(a, b)

    def test_different_inputs_decorrelated(self) -> None:
        emb = HashProjectionEmbedder(dim=128)
        a = emb.embed("place-A")
        b = emb.embed("place-B")
        # Different inputs should not collide and should be far from
        # perfectly aligned. Threshold is loose; this is a sanity check,
        # not a quality guarantee.
        sim = cosine_similarity(a, b)
        self.assertLess(abs(sim), 0.5)

    def test_invalid_dim_rejected(self) -> None:
        with self.assertRaises(ValueError):
            HashProjectionEmbedder(dim=0)
        with self.assertRaises(ValueError):
            HashProjectionEmbedder(dim=-1)

    def test_supports_float_sequence_and_string(self) -> None:
        emb = HashProjectionEmbedder(dim=8)
        self.assertEqual(len(emb.embed("text")), 8)
        self.assertEqual(len(emb.embed([0.1, 0.2, 0.3])), 8)


class CosineSimilarityTests(unittest.TestCase):
    def test_identical_vectors_similarity_one(self) -> None:
        v = [1.0, 0.0, 0.0]
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0, places=6)

    def test_orthogonal_vectors_similarity_zero(self) -> None:
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        self.assertAlmostEqual(cosine_similarity(a, b), 0.0, places=6)

    def test_zero_vector_returns_zero(self) -> None:
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 1.0]), 0.0)

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
