"""ragSlam — SLAM as queries against a RAG database.

The pure-Python core (this package) is importable without ROS installed.
The ROS 2 entry point lives in :mod:`rag_slam.rag_slam_node` and is only
imported when ``rclpy`` is available.
"""

from rag_slam.embeddings import Embedder, HashProjectionEmbedder
from rag_slam.rag_store import MemoryEntry, QueryResult, RagStore, InMemoryRagStore
from rag_slam.query_engine import QueryEngine

__all__ = [
    "Embedder",
    "HashProjectionEmbedder",
    "MemoryEntry",
    "QueryResult",
    "RagStore",
    "InMemoryRagStore",
    "QueryEngine",
]

__version__ = "0.0.1"
