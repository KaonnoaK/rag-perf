import time
import json
import os
import csv
from datetime import datetime
from sentence_transformers import SentenceTransformer
from src.retriever import load_index, retrieve
from src.llm import generate

class RAGProfiler:
    def __init__(self, index_name, model_name, llm_model, k=5):
        self.index_name = index_name
        self.model_name = model_name
        self.llm_model = llm_model
        self.k = k
        self.results = []

        print(f"Loading embedding model: {model_name}")
        self.embed_model = SentenceTransformer(model_name)

        print(f"Loading index: {index_name}")
        self.index, self.chunks = load_index(index_name)

    def run_query(self, query, relevance_score=None):
        """
        Run one query through full RAG pipeline.
        Returns timing breakdown + answer.
        relevance_score: optional 1-3 manual rating of answer quality
        """
        results, embed_time, retrieve_time = retrieve(
            query, self.index, self.chunks, self.embed_model, k=self.k
        )

        answer, llm_time = generate(
            query, results, model_path=self.llm_model
        )

        total_time = embed_time + retrieve_time + llm_time

        record = {
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'index_name': self.index_name,
            'embed_model': self.model_name,
            'llm_model': os.path.basename(self.llm_model),
            'k': self.k,
            'embed_time_ms': round(embed_time * 1000, 2),
            'retrieve_time_ms': round(retrieve_time * 1000, 2),
            'llm_time_s': round(llm_time, 2),
            'total_time_s': round(total_time, 2),
            'llm_pct': round((llm_time / total_time) * 100, 1),
            'top_source': results[0]['source'] if results else 'none',
            'relevance_score': relevance_score,
            'answer': answer
        }

        self.results.append(record)
        self._print_record(record)
        return record

    def _print_record(self, r):
        print(f"\n{'='*55}")
        print(f"Query: {r['query'][:60]}")
        print(f"  Embed:    {r['embed_time_ms']}ms")
        print(f"  Retrieve: {r['retrieve_time_ms']}ms")
        print(f"  LLM:      {r['llm_time_s']}s  ({r['llm_pct']}% of total)")
        print(f"  Total:    {r['total_time_s']}s")
        print(f"  Source:   {r['top_source']}")
        print(f"  Answer:   {r['answer'][:150]}...")

    def save(self, filename=None):
        """Save all results to CSV for analysis."""
        os.makedirs('results', exist_ok=True)
        if filename is None:
            filename = f"results/experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

        if not self.results:
            print("No results to save.")
            return

        with open(filename, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.results[0].keys())
            writer.writeheader()
            writer.writerows(self.results)

        print(f"\nSaved {len(self.results)} records → {filename}")
        return filename

    def summary(self):
        """Print average latency breakdown across all queries."""
        if not self.results:
            print("No results yet.")
            return

        n = len(self.results)
        avg_embed = sum(r['embed_time_ms'] for r in self.results) / n
        avg_retrieve = sum(r['retrieve_time_ms'] for r in self.results) / n
        avg_llm = sum(r['llm_time_s'] for r in self.results) / n
        avg_total = sum(r['total_time_s'] for r in self.results) / n
        avg_llm_pct = sum(r['llm_pct'] for r in self.results) / n

        print(f"\n{'='*55}")
        print(f"SUMMARY — {n} queries")
        print(f"  Avg Embed:    {avg_embed:.1f}ms")
        print(f"  Avg Retrieve: {avg_retrieve:.2f}ms")
        print(f"  Avg LLM:      {avg_llm:.1f}s  ({avg_llm_pct:.1f}% of total)")
        print(f"  Avg Total:    {avg_total:.1f}s")
        print(f"{'='*55}")


if __name__ == '__main__':
    # Baseline test — Q4 model, 5 sysadmin queries
    profiler = RAGProfiler(
        index_name='minilm_flat_300',
        model_name='all-MiniLM-L6-v2',
        llm_model='models/mistral-7b-instruct-v0.2.Q4_K_M.gguf',
        k=5
    )

    queries = [
        "how to reset a user password",
        "how to add a new user account",
        "what to do when network is down",
        "how to check disk usage",
        "how to restart a service"
    ]

    for q in queries:
        profiler.run_query(q)

    profiler.summary()
    profiler.save('results/baseline_Q4.csv')
