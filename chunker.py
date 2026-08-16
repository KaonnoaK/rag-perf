import os
import json

def load_documents(data_dir='data/raw'):
    """Load all .txt files from the data directory."""
    docs = []
    for fname in os.listdir(data_dir):
        if fname.endswith('.txt'):
            fpath = os.path.join(data_dir, fname)
            with open(fpath, 'r', errors='ignore') as f:
                text = f.read()
            docs.append({'filename': fname, 'text': text})
    print(f"Loaded {len(docs)} documents")
    return docs

def chunk_document(text, chunk_size=300, overlap=50):
    """
    Split text into chunks of ~chunk_size words with overlap.
    overlap = how many words from previous chunk to repeat.
    This helps avoid cutting context at boundaries.
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap  # slide forward, keeping overlap

    return chunks

def chunk_all_documents(docs, chunk_size=300, overlap=50):
    """Chunk all documents and return flat list with metadata."""
    all_chunks = []
    for doc in docs:
        chunks = chunk_document(doc['text'], chunk_size, overlap)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                'chunk_id': f"{doc['filename']}__chunk{i}",
                'source': doc['filename'],
                'text': chunk
            })
    return all_chunks

if __name__ == '__main__':
    # Test it
    docs = load_documents()
    chunks = chunk_all_documents(docs, chunk_size=300, overlap=50)
    print(f"Total chunks: {len(chunks)}")
    print(f"\nSample chunk:\n{chunks[0]['text'][:200]}")
    
    # Save chunks to disk
    os.makedirs('data/chunks', exist_ok=True)
    with open('data/chunks/chunks_300_50.json', 'w') as f:
        json.dump(chunks, f)
    print(f"\nSaved to data/chunks/chunks_300_50.json")
