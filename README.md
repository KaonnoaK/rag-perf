
# RAG Performance Engineering Study

> *A systematic performance study on a Retrieval-Augmented Generation pipeline built from primitives over a real-world domain-specific corpus.*

---

## What This Is

A from-scratch RAG pipeline — no LangChain, no managed vector DB — built over a real internal technical documentation corpus (125 pages, 824 chunks). The goal was not to build a chatbot. The goal was to **systematically measure what makes RAG slow and inaccurate, then fix it.**

Every design decision is driven by a measurable finding.

---

## Architecture

Query
│
▼
Query Expansion ← bridges vocabulary gap between user language and doc language
│
├──► FAISS Semantic Search ← finds conceptually similar chunks (MiniLM-L6-v2)
│
└──► BM25 Keyword Search ← finds exact domain-specific terms
│
▼
Hybrid Score = α × semantic + (1-α) × keyword [α = 0.7]
│
▼
Top-k Chunks (k=3)
│
▼
Local LLM Inference ← Mistral 7B / Phi-3 Mini / TinyLlama
│ running via llama.cpp on Apple Silicon
▼
Answer + Latency Breakdown

**Stack:** Python · FAISS · BM25 (rank_bm25) · sentence-transformers · llama.cpp · Apple M1 Air

---

## Key Findings

### Finding 1 — LLM Inference Dominates (99.7% of Total Latency)

| Stage | Avg Time | % of Total |
|---|---|---|
| Embedding | 270ms | 0.27% |
| Retrieval | 5.8ms | 0.006% |
| LLM Inference | 98.5s | 99.7% |
| **Total** | **98.8s** | — |

**Root cause:** Memory-bandwidth bound on Apple M1 Air (~68 GB/s unified memory). Each token generation requires loading billions of weights from RAM — same bottleneck as server-side inference at smaller scale.

---

### Finding 2 — Semantic Search Fails on Domain-Specific Proper Nouns

Pure FAISS semantic search (MiniLM-L6) retrieved wrong documents for queries containing internal system names not present in MiniLM's training data. Out-of-vocabulary proper nouns have near-random embedding representations — retrieval degrades to random for these terms.

**Fix:** Hybrid BM25+FAISS retrieval with targeted query expansion improved source retrieval accuracy from **3/10 → 9/10**.

| Retrieval Method | Correct Source Retrieved |
|---|---|
| FAISS only | ✗ Wrong document |
| BM25 only | ✗ Wrong document |
| Hybrid (α=0.7) | ✓ Correct document |

---

### Finding 3 — Chunking Strategy Determines Retrieval Correctness

Naive word-count chunking (300 words, 50-word overlap) separated section headers from their content by up to 187 lines in long documents. A section header appeared in a different chunk from the actual content it described — retrieval found the header but not the steps.

**Fix:** Section-aware chunking — parse by document headers, keep each section together, prepend `[Topic: header]` to every chunk.

---

### Finding 4 — Model Size vs Speed Tradeoff

| Model | Parameters | Avg LLM Time | Speedup | Quality (manual eval) |
|---|---|---|---|---|
| Mistral 7B Q4 | 7B | 98.5s | 1× | 9/10 |
| Phi-3 Mini Q4 | 3.8B | 28.0s | **3.5×** | 7/10 |
| TinyLlama Q4 | 1.1B | 13.6s | **7.2×** | 5/10 |

**Key observation:** Phi-3 Mini required a different prompt template vs Mistral. Model swapping is not plug-and-play — prompt format adaptation is required per architecture. TinyLlama produced incoherent output on 2/10 complex queries despite being fastest.

---

## Project Structure

rag-perf-study/
├── chunker.py — naive word-count chunker (baseline)
├── smart_chunker.py — section-aware chunker (production)
├── embedder.py — FAISS index builder
├── retriever.py — pure semantic retriever (baseline)
├── hybrid_retriever.py — BM25 + FAISS hybrid retriever
├── query_expand.py — domain-specific query expansion
├── llm.py — local LLM inference via llama.cpp
├── profiler.py — per-query latency breakdown logger
├── run_experiment.py — experiment runner (model × config)
├── plot_results.py — results visualization
└── results/ — experiment CSVs and charts
