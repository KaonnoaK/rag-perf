import json
import numpy as np
import faiss
import time
import os
from sentence_transformers import SentenceTransformer

def embed_chunks(chunks, model_name='all-MiniLM-L6-v2', batch_size=32):
    """
    Embed all chunks and return vectors + timing info.
    """
    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)
    
    texts = [c['text'] for c in chunks]
    
    print(f"Embedding {len(texts)} chunks (batch_size={batch_size})...")
    start = time.perf_counter()
    
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    
    embed_time = time.perf_counter() - start
    print(f"Embed time: {embed_time:.3f}s")
    print(f"Embedding shape: {embeddings.shape}")
    
    return embeddings, embed_time

def build_faiss_index(embeddings, index_type='flat'):
    """
    Build a FAISS index from embeddings.
    index_type: 'flat' (exact) or 'ivf' (approximate, faster at scale)
    """
    dim = embeddings.shape[1]
    
    start = time.perf_counter()
    
    if index_type == 'flat':
        index = faiss.IndexFlatL2(dim)
    elif index_type == 'ivf':
        quantizer = faiss.IndexFlatL2(dim)
        nlist = max(4, int(len(embeddings) ** 0.5))  # sqrt of corpus size
        index = faiss.IndexIVFFlat(quantizer, dim, nlist)
        index.train(embeddings.astype('float32'))
    
    index.add(embeddings.astype('float32'))
    build_time = time.perf_counter() - start
    
    print(f"Index type: {index_type} | Vectors: {index.ntotal} | Build time: {build_time:.3f}s")
    return index, build_time

def save_index(index, embeddings, chunks, name='default'):
    """Save index + metadata to disk so we don't re-embed every run."""
    os.makedirs('data/index', exist_ok=True)
    faiss.write_index(index, f'data/index/{name}.faiss')
    np.save(f'data/index/{name}_embeddings.npy', embeddings)
    with open(f'data/index/{name}_chunks.json', 'w') as f:
        json.dump(chunks, f)
    print(f"Saved index: data/index/{name}.faiss")

if __name__ == '__main__':
    # Load chunks
    with open('data/chunks/chunks_300_50.json') as f:
        chunks = json.load(f)
    
    # Embed
    embeddings, embed_time = embed_chunks(chunks, model_name='all-MiniLM-L6-v2', batch_size=32)
    
    # Build flat index
    index, build_time = build_faiss_index(embeddings, index_type='flat')
    
    # Save
    save_index(index, embeddings, chunks, name='minilm_flat_300')
    
    print(f"\nTotal setup time: {embed_time + build_time:.3f}s")

