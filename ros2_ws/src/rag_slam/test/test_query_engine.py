"""Unit tests for :mod:`rag_slam.query_engine`.

QueryEngine is the retrieval brain: bug here means the SLAM system
either (a) misses relevant submaps the embedder did surface, or (b)
returns confident-looking matches that are physically far away. Both
are loop-closure correctness issues. Cover the corners.
"""

from __future__ import annotations

import unittest

from rag_slam.query_engine import QueryEngine
from rag_slam.rag_store import InMemoryRagStore, RagStore


class _StubEmbedder:
    """Returns ``observation`` unchanged when given a sequence."""

    def embed(self, observation):  # type: ignore[no-untyped-def]
        return list(observation)


def _make_engine() -> tuple[QueryEngine, RagStore, dict[str, int]]:
    store = InMemoryRagStore()
    engine = QueryEngine(_StubEmbedder(), store)
    return engine, store, {}


class QueryEngineTests(unittest.TestCase):
    def test_zero_k_returns_empty(self) -> None:
        engine, store, _ = _make_engine()
        store.add([1.0, 0.0])
        self.assertEqual(engine.query([1.0, 0.0], k=0), [])

    def test_negative_k_returns_empty(self) -> None:
        engine, _, _ = _make_engine()
        self.assertEqual(engine.query([1.0, 0.0], k=-3), [])

    def test_basic_top_k(self) -> None:
        engine, store, ids = _make_engine()
        ids["a"] = store.add([1.0, 0.0])
        ids["b"] = store.add([0.0, 1.0])
        ids["c"] = store.add([1.0, 1.0])
        results = engine.query([1.0, 0.0], k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].entry.id, ids["a"])

    def test_pose_filter_drops_far_entries(self) -> None:
        engine, store, ids = _make_engine()
        ids["near"] = store.add([1.0, 0.0], metadata={"pose": (0.1, 0.0)})
        ids["far"] = store.add([1.0, 0.0], metadata={"pose": (10.0, 0.0)})
        results = engine.query(
            [1.0, 0.0],
            k=5,
            pose_prior=(0.0, 0.0),
            max_pose_distance=1.0,
        )
        result_ids = [r.entry.id for r in results]
        self.assertIn(ids["near"], result_ids)
        self.assertNotIn(ids["far"], result_ids)

    def test_pose_filter_lenient_for_missing_pose(self) -> None:
        # Entries without a pose must NOT be silently filtered out --
        # otherwise we lose recall on legacy data.
        engine, store, ids = _make_engine()
        ids["anon"] = store.add([1.0, 0.0])
        results = engine.query(
            [1.0, 0.0],
            k=5,
            pose_prior=(0.0, 0.0),
            max_pose_distance=0.01,
        )
        self.assertEqual([r.entry.id for r in results], [ids["anon"]])

    def test_pose_filter_requires_both_arguments(self) -> None:
        # Passing only pose_prior or only max_pose_distance must be a
        # no-op (the implementation only filters when both are set).
        engine, store, ids = _make_engine()
        ids["far"] = store.add([1.0, 0.0], metadata={"pose": (10.0, 0.0)})
        only_prior = engine.query([1.0, 0.0], k=1, pose_prior=(0.0, 0.0))
        only_dist = engine.query([1.0, 0.0], k=1, max_pose_distance=0.01)
        self.assertEqual([r.entry.id for r in only_prior], [ids["far"]])
        self.assertEqual([r.entry.id for r in only_dist], [ids["far"]])

    def test_pose_filter_overfetches(self) -> None:
        # Three "close enough" wins out of five candidates should still
        # yield k=3 even after filtering -- engine has to over-fetch.
        engine, store, ids = _make_engine()
        ids["n1"] = store.add([1.0, 0.0], metadata={"pose": (0.0, 0.0)})
        ids["n2"] = store.add([0.95, 0.05], metadata={"pose": (0.1, 0.0)})
        ids["n3"] = store.add([0.9, 0.1], metadata={"pose": (0.2, 0.0)})
        ids["f1"] = store.add([0.85, 0.15], metadata={"pose": (50.0, 0.0)})
        ids["f2"] = store.add([0.8, 0.2], metadata={"pose": (60.0, 0.0)})
        results = engine.query(
            [1.0, 0.0],
            k=3,
            pose_prior=(0.0, 0.0),
            max_pose_distance=1.0,
        )
        result_ids = {r.entry.id for r in results}
        self.assertEqual(result_ids, {ids["n1"], ids["n2"], ids["n3"]})


if __name__ == "__main__":
    unittest.main()
