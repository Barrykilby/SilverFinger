# SilverFinger

Local embedding, retrieval, and recommendation engine built on DuckDB and ONNX. Designed as a memory backend for AI coding agents — stores items with embeddings, performs hybrid search (vector + keyword), reranks with cross-encoders, classifies with zero-shot NLI, and discovers structure via clustering and entity extraction.

## Features

- **Hybrid search** — Vector similarity (BGE-small) fused with BM25 keyword search, with configurable weights
- **Cross-encoder reranking** — Optional second-stage reranking for precision using MiniLM cross-encoder
- **Zero-shot classification** — DeBERTa-v3 NLI entailment scoring for classifying text into arbitrary labels without training data
- **Spreading activation** — Link-based relevance propagation across related items
- **Deduplication** — Configurable similarity threshold prevents near-duplicate storage, auto-creates links between related items
- **Clustering** — Cosine-similarity-based grouping with centroid tracking
- **Entity extraction** — Named entity recognition from item content
- **Collaborative filtering** — Item-based recommendations from liked/disliked signals

## Architecture

SilverFinger runs as a daemon with a Unix socket (JSON-RPC 2.0) and optionally as an HTTP server.

```
┌─────────────────────────────────────────┐
│              Clients                     │
│  (FingerPie, CLI, HTTP)                 │
└──────────┬──────────────────────────────┘
           │ JSON-RPC 2.0 / REST
           ▼
┌─────────────────────────────────────────┐
│           SilverFinger                   │
│                                         │
│  ┌─────────────┐  ┌──────────────────┐  │
│  │ Daemon      │  │ HTTP Server      │  │
│  │ Unix Socket │  │ Axum             │  │
│  └──────┬──────┘  └────────┬─────────┘  │
│         │                  │            │
│         ▼                  ▼            │
│  ┌──────────────────────────────────┐   │
│  │         Handler Layer            │   │
│  └──────────────┬───────────────────┘   │
│                 │                       │
│  ┌──────────────┼───────────────────┐   │
│  │              ▼                   │   │
│  │  ┌─────────────────────────┐     │   │
│  │  │  Hybrid Retriever       │     │   │
│  │  │  vector + keyword       │     │   │
│  │  │  + cross-encoder rerank │     │   │
│  │  │  + spreading activation │     │   │
│  │  └─────────────────────────┘     │   │
│  │                                  │   │
│  │  ┌───────────┐ ┌──────────────┐  │   │
│  │  │ Embeddings│ │ Classifier   │  │   │
│  │  │ BGE-small │ │ DeBERTa NLI  │  │   │
│  │  │ (ONNX)    │ │ (ONNX)       │  │   │
│  │  └───────────┘ └──────────────┘  │   │
│  │                                  │   │
│  │  ┌──────────────────────────┐    │   │
│  │  │  DuckDB Storage          │    │   │
│  │  │  items, collections,     │    │   │
│  │  │  links, clusters,        │    │   │
│  │  │  entities                │    │   │
│  │  └──────────────────────────┘    │   │
│  └──────────────────────────────────┘   │
└─────────────────────────────────────────┘
```

## Quick Start

### Build

```bash
cargo build --release
```

### Initialize

```bash
silver-finger init
```

This creates the data directory at `~/.local/share/silver-finger/` and downloads ONNX model files (BGE-small embeddings, optional cross-encoder and DeBERTa classifier).

### Run as daemon

```bash
silver-finger daemon
```

Listens on Unix socket at `~/.local/share/silver-finger/silver-finger.sock`.

### Run as HTTP server

```bash
silver-finger serve --host 0.0.0.0 --port 8080
```

### CLI queries

```bash
# Insert an item
silver-finger query --collection memories --insert "Pi extension connects to SilverFinger via Unix socket"

# Search
silver-finger query --collection memories "Unix socket connection"

# Stats
silver-finger stats
```

## Daemon Protocol (JSON-RPC 2.0)

Connect to the Unix socket and send newline-delimited JSON:

```json
{"jsonrpc":"2.0","id":1,"method":"ping","params":{}}
```

### Methods

| Method | Description |
|--------|-------------|
| `ping` | Health check |
| `get_stats` | Collection counts, links, clusters, entities |
| `insert_item` | Insert an item (auto-embeds if model loaded) |
| `insert_item_with_dedup` | Insert with dedup threshold + auto-linking |
| `get_item` | Fetch item by ID |
| `delete_item` | Delete item by ID |
| `list_items` | List items, optionally filtered by collection |
| `search` | Hybrid search (vector + keyword) |
| `search_with_context` | Dual-query search (precision + recall) |
| `embed_text` | Get embedding vector for text |
| `classify` | Zero-shot classification into arbitrary labels |
| `trigger_clustering` | Run clustering + entity extraction |
| `list_clusters` | List discovered clusters |
| `list_entities` | List extracted entities |

## HTTP API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check + uptime |
| `/stats` | GET | Storage statistics |
| `/collections` | POST | Create collection |
| `/collections` | GET | List collections |
| `/collections/{name}` | DELETE | Delete collection |
| `/items` | POST | Insert item (auto-embeds, dedup, link) |
| `/items/{id}` | GET | Get item |
| `/items/{id}` | DELETE | Delete item |
| `/search` | POST | Search (modes: `hybrid`, `vector`, `keyword`) |
| `/classify` | POST | Zero-shot classification |
| `/batch/embed` | POST | Batch embed texts |
| `/cluster` | POST | Trigger clustering |
| `/clusters/{collection}` | GET | List clusters |

## Data Model

### Item

```rust
struct Item {
    id: String,
    content: String,
    embedding: Option<Vec<f32>>,
    collection: String,
    metadata: serde_json::Value,
    tags: Vec<String>,
    created_at: DateTime<Utc>,
    updated_at: DateTime<Utc>,
}
```

Items live in **collections** (e.g. `memories`, `observations`, `sessions`). Each item can have arbitrary JSON metadata and string tags. Embeddings are generated automatically on insert when the model is loaded.

### Links

Items are automatically linked when `insert_item_with_dedup` finds items above the link threshold (default 0.50) but below the dedup threshold (default 0.90). Links power spreading activation during search.

### Search with Context

The `search_with_context` method accepts two queries:
- **current_query** — the user's exact prompt, used for keyword search (precision)
- **enriched_query** — current + recent context, used for vector search (recall)

Results are fused, optionally reranked by cross-encoder, then refined with MMR diversity, link boosting, and cluster-aware limits.

## Models

SilverFinger uses ONNX models stored in `~/.local/share/silver-finger/models/`:

| Model | File | Purpose |
|-------|------|---------|
| BGE-small-en-v1.5 | `bge-small-en-v1.5.onnx` | 384-dim embeddings |
| MiniLM cross-encoder | `ms-marco-MiniLM-L-6-v2.onnx` | Reranking |
| DeBERTa-v3-xsmall | `deberta-v3-xsmall-zeroshot.onnx` | Zero-shot classification |

All models are optional — SilverFinger degrades gracefully (keyword-only search, no reranking, no classification).

CUDA is used automatically when available, otherwise falls back to CPU.

## Integration

SilverFinger is designed as a backend for [FingerPie](https://github.com/Barrykilby/FingerPie), a Pi coding agent extension that provides automatic memory persistence across sessions. It can also be used standalone via the CLI, HTTP API, or Unix socket.

## License

MIT
