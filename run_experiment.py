import sys
import csv
import os
from datetime import datetime
from sentence_transformers import SentenceTransformer
from src.hybrid_retriever import load_chunks, build_bm25, hybrid_retrieve
from src.query_expand import expand_query
from src.llm import generate

QUERIES = [
    "how to create LDAP account",
    "how to create bhairav account",
    "how to create sandesh account",
    "3rd floor switch is down what to do",
    "how to do bhairav ip blocking",
    "adding member to mailing list",
    "what to do after preliminary shortlist in phd admission",
    "how to setup the TA preference form",
    "steps for configuring DHCP snooping or stopping DHCP relay",
    "wifi not working troubleshooting"
]

MODELS = {
    'Q4':   'models/mistral-7b-instruct-v0.2.Q4_K_M.gguf',
    'PHI3': 'models/Phi-3-mini-4k-instruct-q4.gguf',
    'TINY': 'models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf',
}

def run(model_label, k=3, alpha=0.7):
    llm_path = MODELS[model_label]

    print(f"\nLoading embedding model...")
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')

    print(f"Loading index...")
    index, chunks = load_chunks('minilm_flat_300')
    bm25 = build_bm25(chunks)

    results = []

    for query in QUERIES:
        print(f"\n{'='*55}")
        print(f"Query: {query}")

        # Hybrid retrieval
        retrieved, embed_time, retrieve_time = hybrid_retrieve(
            query, index, chunks, bm25, embed_model, k=k, alpha=alpha
        )

        # LLM generation
        answer, llm_time = generate(query, retrieved, model_path=llm_path)

        total = embed_time + retrieve_time + llm_time

        print(f"  Embed:    {embed_time*1000:.1f}ms")
        print(f"  Retrieve: {retrieve_time*1000:.1f}ms")
        print(f"  LLM:      {llm_time:.1f}s ({llm_time/total*100:.1f}%)")
        print(f"  Total:    {total:.1f}s")
        print(f"  Source:   {retrieved[0]['source'] if retrieved else 'none'}")
        print(f"  Answer:   {answer[:200]}...")

        results.append({
            'query': query,
            'expanded_query': expand_query(query),
            'model': model_label,
            'k': k,
            'alpha': alpha,
            'top_source': retrieved[0]['source'] if retrieved else '',
            'top_header': retrieved[0]['header'] if retrieved else '',
            'embed_ms': round(embed_time * 1000, 2),
            'retrieve_ms': round(retrieve_time * 1000, 2),
            'llm_s': round(llm_time, 2),
            'total_s': round(total, 2),
            'llm_pct': round(llm_time / total * 100, 1),
            'answer': answer
        })

    # Save
    os.makedirs('results', exist_ok=True)
    fname = f"results/hybrid_{model_label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(fname, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # Summary
    n = len(results)
    print(f"\n{'='*55}")
    print(f"SUMMARY — {model_label} | {n} queries | k={k} | alpha={alpha}")
    print(f"  Avg Embed:    {sum(r['embed_ms'] for r in results)/n:.1f}ms")
    print(f"  Avg Retrieve: {sum(r['retrieve_ms'] for r in results)/n:.2f}ms")
    print(f"  Avg LLM:      {sum(r['llm_s'] for r in results)/n:.1f}s")
    print(f"  Avg Total:    {sum(r['total_s'] for r in results)/n:.1f}s")
    print(f"  Saved → {fname}")

if __name__ == '__main__':
    model = sys.argv[1] if len(sys.argv) > 1 else 'Q4'
    if model not in MODELS:
        print(f"Choose: {list(MODELS.keys())}")
    else:
        run(model)
