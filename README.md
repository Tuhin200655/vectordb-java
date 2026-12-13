# VectorDB — High-Performance Vector Database & Local RAG Engine in Pure Java

![Java](https://img.shields.io/badge/Java-ED8B00?style=for-the-badge&logo=openjdk&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-323330?style=for-the-badge&logo=javascript&logoColor=F7DF1E)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)
![PowerShell](https://img.shields.io/badge/PowerShell-5391FE?style=for-the-badge&logo=powershell&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-2F5D50?style=for-the-badge)

A complete, zero-dependency **Vector Database** and **Retrieval-Augmented Generation (RAG)** engine built from scratch in **Java** using only the JDK standard library (`com.sun.net.httpserver.HttpServer`, `java.net.http.HttpClient`, Java records, and virtual threads).

The system implements **HNSW (Hierarchical Navigable Small World)**, **KD-Tree**, and **Brute Force** nearest-neighbor search side-by-side, exposes a full REST API, and includes an interactive web dashboard with a live **2D PCA semantic scatter plot**, algorithm latency benchmarking, and local LLM-powered document Q&A via **Ollama**.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [System Architecture](#system-architecture)
4. [Algorithm Deep Dive & Complexity Analysis](#algorithm-deep-dive--complexity-analysis)
5. [Distance Metrics](#distance-metrics)
6. [RAG Pipeline & Document Chunking](#rag-pipeline--document-chunking)
7. [Quick Start](#quick-start)
8. [Running Tests](#running-tests)
9. [REST API Reference](#rest-api-reference)
10. [Project Structure](#project-structure)
11. [License](#license)

---

## Project Overview

Modern AI applications rely on vector databases to store high-dimensional embeddings and retrieve semantically similar items in milliseconds. This project demonstrates how production vector databases work internally by implementing the indexing structures, distance functions, concurrent HTTP server, and RAG orchestration from first principles in pure Java—without external frameworks or third-party JARs.

---

## Key Features

| Category | Capability | Details |
|---|---|---|
| **Search Algorithms** | HNSW, KD-Tree, Brute Force | Run any algorithm on demand or benchmark all three simultaneously |
| **Distance Metrics** | Cosine, Euclidean, Manhattan | Configurable per query and benchmark |
| **Interactive Visualizer** | 2D PCA Scatter Plot | Client-side power-iteration PCA projects 16D vectors into 2D semantic clusters |
| **Query Vector Inspector** | 16D Embedding Bar Chart | Live per-dimension breakdown across CS, Math, Food, and Sports subspaces |
| **HNSW Graph Inspector** | Layer & Edge Telemetry | Real-time node and edge counts across all HNSW graph layers (`L0..Lk`) |
| **Document Ingestion** | Overlapping Word Chunker | Splits long documents into 250-word chunks with 30-word overlap |
| **Local AI / RAG** | Ollama Integration | Generates real embeddings (`nomic-embed-text`) and grounded answers (`llama3.2`) |
| **Zero Dependencies** | Pure JDK (Java 21+) | Compiles and runs directly with `javac` / `java`—no Maven or Gradle required |

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         Web Dashboard (index.html)                       │
│   2D PCA Scatter Plot  ·  16D Vector Chart  ·  Benchmark  ·  RAG Chat    │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     │ HTTP / JSON (REST API on :8080)
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                  VectorDbServer (JDK HttpServer + Virtual Threads)       │
├────────────────────────────────────┬─────────────────────────────────────┤
│         VectorDB (16D Demo)        │       DocumentDB (Real Embeddings)  │
│  ┌──────────────┬───────────────┐  │  ┌───────────────┬───────────────┐  │
│  │  BruteForce  │    KDTree     │  │  │  TextChunker  │  HNSW (768D)  │  │
│  │    O(N·d)    │  O(log N) avg │  │  │ (250w / 30w)  │  + BF (<10)   │  │
│  └──────────────┴───────────────┘  │  └───────────────┴───────────────┘  │
│  ┌──────────────────────────────┐  │                 │                   │
│  │      HNSW (M=16, ef=200)     │  │                 ▼                   │
│  └──────────────────────────────┘  │          OllamaClient               │
└────────────────────────────────────┴─────────────────┬───────────────────┘
                                                       │ HTTP (:11434)
                                                       ▼
                                          ┌─────────────────────────┐
                                          │      Local Ollama       │
                                          │  • nomic-embed-text     │
                                          │  • llama3.2             │
                                          └─────────────────────────┘
```

### Core Components (`com.vectordb`)

- **`Main`**: Initializes `VectorDB`, `DocumentDB`, and `OllamaClient`, loads 20 pre-configured 16D semantic vectors (`DemoData`), checks Ollama availability, and starts `VectorDbServer`.
- **`VectorDbServer`**: Embedded HTTP server using `Executors.newVirtualThreadPerTaskExecutor()` for non-blocking concurrent request handling, CORS support, and static serving of `index.html`.
- **`VectorDB`**: Thread-safe (`synchronized`) index manager keeping `BruteForce`, `KDTree`, and `HNSW` in sync across inserts, deletes, searches, and microsecond-precision benchmarks.
- **`DocumentDB`**: Thread-safe document store for variable-dimension Ollama embeddings, using `BruteForce` for small collections (`< 10` chunks) and `HNSW` for larger collections, with a cosine distance threshold (`<= 0.7`).
- **`JsonUtil`**: Lightweight, zero-dependency JSON serializer and parser with `Locale.ROOT` formatting.

---

## Algorithm Deep Dive & Complexity Analysis

| Algorithm | Time Complexity (Query) | Space Complexity | Exactness | Behavior in High Dimensions |
|---|---|---|---|---|
| **Brute Force** | $O(N \cdot d)$ | $O(N \cdot d)$ | Exact | Linear scan; predictable baseline |
| **KD-Tree** | $O(\log N)$ avg, $O(N)$ worst | $O(N \cdot d)$ | Exact | Axis-aligned pruning degrades as $d$ grows (curse of dimensionality) |
| **HNSW** | $O(\log N)$ | $O(N \cdot M)$ | Approximate | Scales to 768D+ embeddings without axis-bound degradation |

### HNSW Parameters Used
- **Max connections per node (`M`)**: `16` (`M0 = 32` at Layer 0)
- **Construction beam width (`efBuild`)**: `200`
- **Search beam width (`ef`)**: `50`
- **Level multiplier (`mL`)**: `1.0 / ln(M)`
- **Deletion**: Removes node references across all neighbor lists and updates the entry point if needed.

---

## Distance Metrics

Given two vectors $\mathbf{a}, \mathbf{b} \in \mathbb{R}^d$:

- **Cosine Distance**:
  $$1 - \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \, \|\mathbf{b}\|_2}$$
  *(Returns `1.0` if either vector norm is near zero.)*
- **Euclidean Distance**:
  $$\sqrt{\sum_{i=1}^{d} (a_i - b_i)^2}$$
- **Manhattan Distance**:
  $$\sum_{i=1}^{d} |a_i - b_i|$$

---

## RAG Pipeline & Document Chunking

1. **Chunking (`TextChunker`)**: Documents exceeding 250 words are split into 250-word windows with a 30-word overlap (`step = 220`) to preserve cross-boundary context.
2. **Embedding (`OllamaClient.embed`)**: Each chunk is sent to Ollama's `/api/embeddings` endpoint using `nomic-embed-text`.
3. **Indexing (`DocumentDB`)**: Chunk embeddings are indexed in `HNSW` using Cosine distance.
4. **Retrieval & Generation (`/doc/ask`)**:
   - The user's question is embedded via `nomic-embed-text`.
   - Top-$k$ chunks within cosine distance `<= 0.7` are retrieved.
   - Retrieved chunks are formatted into a grounded prompt and sent to `llama3.2` via `/api/generate` (`stream: false`).

---

## Quick Start

### Prerequisites

1. **Java JDK 21+** (verify with `java -version` and `javac -version`).
2. **Ollama** *(optional for Tab 1 demo vector search; required for Tab 2 Documents and Tab 3 Ask AI)*:
   ```powershell
   ollama pull nomic-embed-text
   ollama pull llama3.2
   ```

### Run on Windows (PowerShell)

Use the included helper script:
```powershell
.\run.ps1
```

Or compile and run manually:
```powershell
New-Item -ItemType Directory -Force -Path "out" | Out-Null
$sources = Get-ChildItem -Recurse -Filter "*.java" -Path "src\main\java" | ForEach-Object { $_.FullName }
javac -d out $sources
java -cp out com.vectordb.Main
```

*(Optionally pass a custom port as an argument: `.\run.ps1 9090` or `java -cp out com.vectordb.Main 9090`.)*

Open **http://localhost:8080** in your browser.

---

## Running Tests

The project includes a self-contained unit and HTTP integration test suite (`VectorDbTest.java`) covering distance metrics, text chunking, JSON parsing, BruteForce/KDTree/HNSW search & deletion, `DocumentDB`, and all REST/RAG endpoints using a mock Ollama server:

```powershell
New-Item -ItemType Directory -Force -Path "out\main", "out\test" | Out-Null
$mainSrc = Get-ChildItem -Recurse -Filter "*.java" -Path "src\main\java" | ForEach-Object { $_.FullName }
javac -d out\main $mainSrc
$testSrc = Get-ChildItem -Recurse -Filter "*.java" -Path "src\test\java" | ForEach-Object { $_.FullName }
javac -cp out\main -d out\test $testSrc
java -cp "out\main;out\test" com.vectordb.VectorDbTest
```

---

## REST API Reference

### Demo Vector Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | K-NN search across `hnsw`, `kdtree`, or `bruteforce` |
| `POST` | `/insert` | Insert a 16D demo vector (`{"metadata","category","embedding"}`) |
| `DELETE` | `/delete/:id` | Delete a demo vector by ID |
| `GET` | `/items` | List all demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Benchmark BruteForce vs KD-Tree vs HNSW latency ($\mu\text{s}$) |
| `GET` | `/hnsw-info` | Inspect HNSW layers, nodes, and edges |
| `GET` | `/stats` | Database vector count, dimensions, algorithms, and metrics |

### Document & RAG Endpoints

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Chunk, embed via Ollama, and store document |
| `GET` | `/doc/list` | — | List all stored document chunks with word counts |
| `DELETE` | `/doc/delete/:id` | — | Delete a document chunk by ID |
| `POST` | `/doc/search` | `{"question":"...","k":3}` | Retrieve top-$k$ matching chunk IDs and distances |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | Full RAG pipeline: embed, retrieve context, generate answer |
| `GET` | `/status` | — | Ollama availability, model names, and index counts |

### Example Requests

```powershell
# K-NN Search
curl "http://localhost:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"

# Benchmark all three algorithms
curl "http://localhost:8080/benchmark?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=5&metric=cosine"
```

---

## Project Structure

```
.
├── .gitignore                                  # Ignores compiled class/out artifacts
├── index.html                                  # Web UI (PCA scatter plot, benchmark, RAG chat)
├── run.ps1                                     # PowerShell compile & run script
├── README.md                                   # Project report & documentation
├── src/
│   ├── main/java/com/vectordb/
│   │   ├── Main.java                           # Application entry point
│   │   ├── VectorDbServer.java                 # Embedded JDK HTTP REST server
│   │   ├── VectorDB.java                       # Unified 16D demo index (BruteForce + KDTree + HNSW)
│   │   ├── DocumentDB.java                     # HNSW-backed document store for Ollama embeddings
│   │   ├── HNSW.java                           # Hierarchical Navigable Small World graph
│   │   ├── KDTree.java                         # K-Dimensional Tree with axis-aligned pruning
│   │   ├── BruteForce.java                     # Exact linear-scan baseline
│   │   ├── DistanceMetric.java                 # Cosine, Euclidean, Manhattan distance metrics
│   │   ├── OllamaClient.java                   # Java HttpClient wrapper for local Ollama API
│   │   ├── TextChunker.java                    # Overlapping word-window chunker (250/30)
│   │   ├── DemoData.java                       # 20 pre-loaded 16D semantic vectors
│   │   ├── JsonUtil.java                       # Zero-dependency JSON helpers
│   │   ├── VectorItem.java                     # Vector item record
│   │   └── SearchResult.java                   # Search result record
│   └── test/java/com/vectordb/
│       └── VectorDbTest.java                   # Unit & HTTP integration tests
```

---

## Author

**Tuhin Santra**  
- GitHub: [@Tuhin200655](https://github.com/Tuhin200655)  
---

## License

MIT License — Copyright (c) 2026 Tuhin Santra. Feel free to use, modify, and distribute.
