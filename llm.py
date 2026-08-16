import time
from llama_cpp import Llama

_llm = None  # global so we load model only once

def load_model(model_path='models/mistral-7b-instruct-v0.2.Q4_K_M.gguf', n_gpu_layers=1):
    global _llm
    if _llm is None:
        print("Loading Mistral (first time is slow)...")
        _llm = Llama(
            model_path=model_path,
            n_gpu_layers=n_gpu_layers,
            n_ctx=8192,        # context window
            verbose=False      # suppress llama.cpp logs
        )
        print("Model loaded.")
    return _llm

def generate(query, retrieved_chunks, 
             model_path='models/mistral-7b-instruct-v0.2.Q4_K_M.gguf', 
             max_tokens=512):
    llm = load_model(model_path)
    retrieved_chunks = retrieved_chunks[:3]
    context = "\n\n".join([f"[Source: {c['source']}]\n{c['text']}" 
                           for c in retrieved_chunks])

    # Detect model and use correct prompt format
    if 'Phi-3' in model_path or 'phi-3' in model_path.lower():
        prompt = f"<|user|>\nYou are a helpful sysadmin assistant. Answer using only the context below. If answer not in context, say 'I don't know.'\n\nContext:\n{context}\n\nQuestion: {query}<|end|>\n<|assistant|>"
    elif 'tinyllama' in model_path.lower():
        prompt = f"<|system|>\nYou are a helpful sysadmin assistant.</s>\n<|user|>\nContext:\n{context}\n\nQuestion: {query}</s>\n<|assistant|>"
    else:  # Mistral default
        prompt = f"<s>[INST] You are a helpful sysadmin assistant. Answer the question using only the context below. If the answer is not in the context, say 'I don't know.'\n\nContext:\n{context}\n\nQuestion: {query} [/INST]"

    t0 = time.perf_counter()
    response = llm(prompt, max_tokens=max_tokens, temperature=0.1, echo=False)
    llm_time = time.perf_counter() - t0

    answer = response['choices'][0]['text'].strip()
    return answer, llm_time
if __name__ == '__main__':
    from sentence_transformers import SentenceTransformer
    from src.retriever import load_index, retrieve

    model = SentenceTransformer('all-MiniLM-L6-v2')
    index, chunks = load_index('minilm_flat_300')

    query = "how to reset a user password"
    results, embed_time, retrieve_time = retrieve(query, index, chunks, model, k=3)

    print(f"Retrieved {len(results)} chunks in {retrieve_time*1000:.2f}ms")
    print("Generating answer...\n")

    answer, llm_time = generate(query, results)

    print(f"Answer:\n{answer}")
    print(f"\nEmbed time:    {embed_time*1000:.2f}ms")
    print(f"Retrieve time: {retrieve_time*1000:.2f}ms")
    print(f"LLM time:      {llm_time:.2f}s")
    print(f"Total:         {embed_time + retrieve_time + llm_time:.2f}s")
