import json
import faiss
import numpy as np
import time
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from src.query_expand import expand_query


def load_chunks(index_name='minilm_flat_300'):
    index = faiss.read_index(f'data/index/{index_name}.faiss')
    with open(f'data/index/{index_name}_chunks.json') as f:
        chunks = json.load(f)
    return index, chunks


def build_bm25(chunks):
    tokenized = [c['text'].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)
    print(f"BM25 index built over {len(chunks)} chunks")
    return bm25


def hybrid_retrieve(query, index, chunks, bm25, model, k=5, alpha=0.7):
    """
    Hybrid retrieval: FAISS semantic + BM25 keyword + query expansion.
    alpha=0.7 → 70% semantic weight, 30% keyword weight.
    """
    t0 = time.perf_counter()
    expanded = expand_query(query)

    # Semantic search
    query_vec = model.encode([expanded], convert_to_numpy=True).astype('float32')
    embed_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    distances, indices = index.search(query_vec, k * 2)

    faiss_scores = {}
    max_dist = max(distances[0]) + 1e-9
    for i, idx in enumerate(indices[0]):
        if idx != -1:
            faiss_scores[idx] = 1 - (distances[0][i] / max_dist)

    # BM25 keyword search
    bm25_raw = bm25.get_scores(expanded.lower().split())
    max_bm25 = max(bm25_raw) + 1e-9
    bm25_scores = {i: score / max_bm25 for i, score in enumerate(bm25_raw)}

    # Combine
    all_indices = set(faiss_scores.keys()) | set(
        sorted(bm25_scores, key=bm25_scores.get, reverse=True)[:k * 2]
    )

    combined = {}
    for idx in all_indices:
        semantic = faiss_scores.get(idx, 0)
        keyword = bm25_scores.get(idx, 0)
        combined[idx] = alpha * semantic + (1 - alpha) * keyword

    top_k = sorted(combined, key=combined.get, reverse=True)[:k]
    retrieve_time = time.perf_counter() - t1

    results = []
    for rank, idx in enumerate(top_k):
        results.append({
            'rank': rank + 1,
            'chunk_idx': idx,
            'hybrid_score': round(combined[idx], 4),
            'semantic_score': round(faiss_scores.get(idx, 0), 4),
            'keyword_score': round(bm25_scores.get(idx, 0), 4),
            'source': chunks[idx]['source'],
            'header': chunks[idx].get('header', ''),
            'text': chunks[idx]['text']
        })

    return results, embed_time, retrieve_time


if __name__ == '__main__':
    model = SentenceTransformer('all-MiniLM-L6-v2')
    index, chunks = load_chunks('minilm_flat_300')
    bm25 = build_bm25(chunks)

    test_queries = [
        "how to create bhairav account",
        "how to create sandesh account",
        "how to create LDAP account",
        "wifi not working troubleshooting",
        "how to do bhairav ip blocking",
        "adding member to mailing list",
    ]

    for query in test_queries:
        expanded = expand_query(query)
        print(f"\n{'='*55}")
        print(f"Query:    {query}")
        print(f"Expanded: {expanded}")

        results, embed_time, retrieve_time = hybrid_retrieve(
            query, index, chunks, bm25, model, k=3, alpha=0.7
        )

        for r in results:
            print(f"\n  [{r['rank']}] {r['source']}")
            print(f"       Topic: {r['header']}")
            print(f"       hybrid={r['hybrid_score']} | sem={r['semantic_score']} | kw={r['keyword_score']}")
            print(f"       {r['text'][:150]}...")
