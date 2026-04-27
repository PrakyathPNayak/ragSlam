"""Unit tests for the RAG store and query engine."""

from __future__ import annotations

import unittest

from rag_slam.embeddings import HashProjectionEmbedder
from rag_slam.map_ingestor import MapIngestor
from rag_slam.query_engine import QueryEngine
from rag_slam.rag_store import InMemoryRagStore


class InMemoryRagStoreTests(unittest.TestCase):
    def test_add_and_len(self) -> None:
        store = InMemoryRagStore()
        self.assertEqual(len(store), 0)
        i0 = store.add([1.0, 0.0])
        i1 = store.add([0.0, 1.0])
        self.assertEqual(len(store), 2)
        self.assertNotEqual(i0, i1)

    def test_query_orders_by_similarity(self) -> None:
        store = InMemoryRagStore()
        store.add([1.0, 0.0], metadata={"label": "x"})
        store.add([0.0, 1.0], metadata={"label": "y"})
        results = store.query([1.0, 0.0], k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].entry.metadata["label"], "x")
        self.assertGreater(results[0].score, results[1].score)

    def test_query_k_zero(self) -> None:
        store = InMemoryRagStore()
        store.add([1.0, 0.0])
        self.assertEqual(store.query([1.0, 0.0], k=0), [])

    def test_metadata_is_copied(self) -> None:
        store = InMemoryRagStore()
        meta = {"pose": (1.0, 2.0, 0.0)}
        store.add([1.0, 0.0], metadata=meta)
        meta["pose"] = (9.9, 9.9, 9.9)  # mutate after insert
        results = store.query([1.0, 0.0], k=1)
        self.assertEqual(results[0].entry.metadata["pose"], (1.0, 2.0, 0.0))


class IngestQueryRoundTripTests(unittest.TestCase):
    def test_ingest_then_query_recovers_same_observation(self) -> None:
        embedder = HashProjectionEmbedder(dim=64)
        store = InMemoryRagStore()
        ingestor = MapIngestor(embedder, store)
        engine = QueryEngine(embedder, store)

        ingestor.ingest("kitchen", pose=(1.0, 2.0, 0.0), timestamp=10.0)
        ingestor.ingest("hallway", pose=(5.0, 2.0, 0.0), timestamp=11.0)
        ingestor.ingest("bedroom", pose=(8.0, 7.0, 0.0), timestamp=12.0)

        results = engine.query("kitchen", k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].entry.metadata["pose"], (1.0, 2.0, 0.0))
        self.assertGreater(results[0].score, 0.999)  # exact match

    def test_pose_prior_filters_distant_entries(self) -> None:
        embedder = HashProjectionEmbedder(dim=64)
        store = InMemoryRagStore()
        ingestor = MapIngestor(embedder, store)
        engine = QueryEngine(embedder, store)

        ingestor.ingest("kitchen", pose=(0.0, 0.0, 0.0))
        ingestor.ingest("kitchen", pose=(100.0, 100.0, 0.0))  # same content, far away

        # Without filter we get both; the closer one should still win on
        # similarity ties because we sort stably. Here the test is the
        # filter behavior:
        results = engine.query(
            "kitchen", k=5, pose_prior=(0.5, 0.5, 0.0), max_pose_distance=2.0
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].entry.metadata["pose"], (0.0, 0.0, 0.0))

    def test_pose_prior_keeps_entries_without_pose(self) -> None:
        embedder = HashProjectionEmbedder(dim=32)
        store = InMemoryRagStore()
        ingestor = MapIngestor(embedder, store)
        engine = QueryEngine(embedder, store)

        ingestor.ingest("hallway")  # no pose
        ingestor.ingest("hallway", pose=(50.0, 50.0, 0.0))

        results = engine.query(
            "hallway", k=5, pose_prior=(0.0, 0.0, 0.0), max_pose_distance=1.0
        )
        # Only the pose-less entry survives the geometric filter.
        self.assertEqual(len(results), 1)
        self.assertNotIn("pose", results[0].entry.metadata)


if __name__ == "__main__":
    unittest.main()
