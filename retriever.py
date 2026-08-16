import json
import faiss
import numpy as np
import time
from sentence_transformers import SentenceTransformer

def load_index(name='minilm_flat_300'):
    """Load saved FAISS index + chunk metadata."""
    index = faiss.read_index(f'data/index/{name}.faiss')
    with open(f'data/index/{name}_chunks.json') as f:
        chunks = json.load(f)
    print(f"Loaded index: {index.ntotal} vectors")
    return index, chunks

def retrieve(query, index, chunks, model, k=5):
    """
    Given a query string, return top-k most relevant chunks.
    Returns chunks + timing breakdown.
    """
    # Embed the query
    t0 = time.perf_counter()
    query_vec = model.encode([query], convert_to_numpy=True).astype('float32')
    embed_time = time.perf_counter() - t0

    # Search FAISS
    t1 = time.perf_counter()
    distances, indices = index.search(query_vec, k)
    retrieve_time = time.perf_counter() - t1

    # Fetch matching chunks
    results = []
    for i, idx in enumerate(indices[0]):
        if idx == -1:
            continue
        results.append({
            'rank': i + 1,
            'score': float(distances[0][i]),
            'source': chunks[idx]['source'],
            'text': chunks[idx]['text']
        })

    return results, embed_time, retrieve_time

if __name__ == '__main__':
    # Load model + index
    model = SentenceTransformer('all-MiniLM-L6-v2')
    index, chunks = load_index('minilm_flat_300')

    # Test with a sysadmin query
    query = "how to reset a user password"
    results, embed_time, retrieve_time = retrieve(query, index, chunks, model, k=3)

    print(f"\nQuery: '{query}'")
    print(f"Embed time:    {embed_time*1000:.2f}ms")
    print(f"Retrieve time: {retrieve_time*1000:.2f}ms")
    print(f"\nTop {len(results)} results:")
    for r in results:
        print(f"\n[Rank {r['rank']}] Source: {r['source']} | Score: {r['score']:.4f}")
        print(f"{r['text'][:200]}...")
