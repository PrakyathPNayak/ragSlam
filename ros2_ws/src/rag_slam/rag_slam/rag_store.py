"""Vector-store interface and an in-memory default backend.

Loop 1 ships a pure-Python in-memory backend so the system has no runtime
dependencies. Real backends (FAISS, Chroma, Qdrant) should subclass
:class:`RagStore` and live alongside this module. **Callers must depend
on the ABC, never on a specific backend.**
"""

from __future__ import annotations

import itertools
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

from rag_slam.embeddings import cosine_similarity


@dataclass(frozen=True)
class MemoryEntry:
    """A single entry in the RAG store.

    ``vector`` is the embedding, already L2-normalized by convention.
    ``metadata`` carries everything else the system might need for
    geometric/temporal filtering: pose, timestamp, sensor source, etc.
    """

    id: int
    vector: tuple[float, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QueryResult:
    """One hit returned by a similarity query."""

    entry: MemoryEntry
    score: float  # cosine similarity in [-1, 1]


class RagStore(ABC):
    """Append-only vector store with top-k similarity search.

    Implementations should be safe to call from a single ROS callback
    thread; concurrent ingestion + query is allowed for the in-memory
    backend (guarded by a lock) but is not part of the abstract contract.
    """

    @abstractmethod
    def add(self, vector: Sequence[float], metadata: dict[str, Any] | None = None) -> int:
        """Insert ``vector`` and return its assigned id."""

    @abstractmethod
    def query(self, vector: Sequence[float], k: int = 5) -> list[QueryResult]:
        """Return up to ``k`` highest-similarity entries, sorted descending."""

    @abstractmethod
    def __len__(self) -> int: ...


class InMemoryRagStore(RagStore):
    """Reference implementation. O(N) per query — fine for thousands of
    entries; swap in FAISS for more.
    """

    def __init__(self) -> None:
        self._entries: list[MemoryEntry] = []
        self._next_id = itertools.count()
        self._lock = threading.Lock()

    def add(self, vector: Sequence[float], metadata: dict[str, Any] | None = None) -> int:
        with self._lock:
            entry_id = next(self._next_id)
            entry = MemoryEntry(
                id=entry_id,
                vector=tuple(vector),
                metadata=dict(metadata) if metadata else {},
            )
            self._entries.append(entry)
            return entry_id

    def query(self, vector: Sequence[float], k: int = 5) -> list[QueryResult]:
        if k <= 0:
            return []
        with self._lock:
            snapshot = list(self._entries)
        scored = [
            QueryResult(entry=e, score=cosine_similarity(vector, e.vector))
            for e in snapshot
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
