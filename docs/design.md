# Design

This document is the engineering counterpart to `.agent/bootstrap.md`. It
restates the problem, summarizes prior work, and pins down the
architecture so subsequent loops can build against a fixed target.

## Problem

Classical SLAM systems carry their own map representation (occupancy grids,
pose graphs, point clouds) and build bespoke modules — place recognition,
loop closure, semantic labeling — on top of it. The SLAM-with-RAG thesis
is that **a single retrieval-augmented database can serve as the map**,
and that all of the above modules collapse into queries against it.

We want to know:

- How well can SLAM be expressed as `db.query(observation)`?
- Where do we need geometric machinery on top of retrieval, and where can
  we get away without it?
- How do we keep the database from blowing up over a long trajectory?

## Prior work

### RAG-SLAM (arXiv:2409.13682)

Couples a retrieval-augmented language/embedding model with a geometric
SLAM frontend. Retrieval enriches semantic mapping and is reported to
help place recognition / loop closure on standard benchmarks.

### Embodied-RAG (Xie et al.)

Egocentric observations are encoded into embeddings and stored as
episodic memories. A retriever fetches relevant memories conditioned on
the current observation; an LLM consumes retrieved memory to ground
its actions.

Known/derivable limitations:

| # | Limitation | ragSlam response |
|---|---|---|
| 1 | Memory grows linearly with trajectory | Hierarchical memory + consolidation (axis 1, 4) |
| 2 | Retrieval quality bottlenecks LLM | Geometry-aware retrieval (axis 2) |
| 3 | Weak long-horizon temporal reasoning | Out of scope for now |
| 4 | Limited generalization | Out of scope for now |
| 5 | LLM latency hurts real-time | Active retrieval (axis 5); local embeddings (axis 7) |
| 6 | Black-box retrieval | All retrieval results carry score + matched fields for inspection |
| 7 | No memory pruning | Consolidation pass (axis 4) |

## Architecture

```
        +-------------------+      +----------------------+
/scan ->|  Sensor frontend  |----->|  Local submap maker  |
/odom ->|  (ROS 2 node)     |      +----------+-----------+
        +-------------------+                 |
                                              v
                                   +---------------------+
                                   |  Embedder           |
                                   |  (interface)        |
                                   +----------+----------+
                                              |
                                              v
+--------------------+        +--------------------------+
|  QueryEngine       |<------>|  RagStore (interface)    |
|  (ROS 2 service +  |        |  + InMemoryRagStore      |
|   CLI)             |        +-------------+------------+
+--------------------+                      |
                                            v
                               +--------------------------+
                               |  LoopClosureDetector     |
                               |  (loop 2)                |
                               +--------------------------+
```

### Module responsibilities

- **Embedder** (`rag_slam/embeddings.py`) — turns observations into fixed-
  dimension vectors. Default: deterministic hash projection (offline,
  zero deps). Future: sentence-transformers / CLIP-small.
- **RagStore** (`rag_slam/rag_store.py`) — append + top-k cosine
  similarity over `(id, vector, metadata)`. Default: in-memory pure
  Python. Future: FAISS / Chroma / Qdrant.
- **MapIngestor** (`rag_slam/map_ingestor.py`) — turns
  `(LaserScan, Odometry)` pairs into memory entries via the embedder
  and inserts them into the store.
- **QueryEngine** (`rag_slam/query_engine.py`) — top-k retrieval with an
  optional geometric filter (pose prior).
- **rag_slam_node** (`rag_slam/rag_slam_node.py`) — ROS 2 wiring. Owns
  one `MapIngestor` and one `QueryEngine`, both pointing at the same
  `RagStore`.

### Interfaces, not implementations

The two extension points — `Embedder` and `RagStore` — are abstract base
classes. Concrete classes live alongside them but **callers must depend
on the ABC**, never on a specific backend. This keeps swap-in of FAISS /
Chroma / a real embedding model to a single line of node configuration.

## Roadmap

- **Loop 1 — bootstrap (this loop).** Project scaffold, agent state files,
  pure-Python core with deterministic stubs.
- **Loop 2 — loop closure as a retrieval query.** First real algorithm.
  See `.agent/next.md`.
- **Loop 3 — Gazebo end-to-end.** A small world + a launch file +
  recorded trajectory; verify that ingestion fills the store and that
  loop closures fire when the robot revisits.
- **Loop 4 — hierarchical memory.** Two-level coarse/fine index in
  `RagStore` with the same external interface.
- **Loop 5+ — real embeddings, real vector store, evaluation harness,
  CI.** Order to be decided based on what loops 2–4 turn up.

## Non-goals

- Beating any specific paper on a specific benchmark in the short term.
- Replacing classical SLAM where it works well (e.g., short trajectories,
  rich features, no semantics).
- Cloud LLM dependence. The default config must run offline.
