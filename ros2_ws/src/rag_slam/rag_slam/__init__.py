"""ragSlam — SLAM as queries against a RAG database.

The pure-Python core (this package) is importable without ROS installed.
The ROS 2 entry point lives in :mod:`rag_slam.rag_slam_node` and is only
imported when ``rclpy`` is available.
"""

from rag_slam.embeddings import Embedder, HashProjectionEmbedder
from rag_slam.loop_closure import LoopClosureConfig, LoopClosureDetector
from rag_slam.map_ingestor import MapIngestor
from rag_slam.query_engine import QueryEngine
from rag_slam.rag_store import InMemoryRagStore, MemoryEntry, QueryResult, RagStore
from rag_slam.types import LoopClosureCandidate, Submap

__all__ = [
    "Embedder",
    "HashProjectionEmbedder",
    "InMemoryRagStore",
    "LoopClosureCandidate",
    "LoopClosureConfig",
    "LoopClosureDetector",
    "MapIngestor",
    "MemoryEntry",
    "QueryEngine",
    "QueryResult",
    "RagStore",
    "Submap",
]

__version__ = "0.0.2"
