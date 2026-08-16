import os
import json

def parse_mediawiki(text, filename):
    """
    Parse MediaWiki text into logical sections.
    Keep each section TOGETHER as one chunk — don't split mid-section.
    If section > max_words, split it but carry the header forward.
    
    WHY: Headers and their content belong together. Splitting at word 
    boundaries destroys the relationship between a section title and 
    its steps. A chunk about "Bhairav account creation" should contain 
    BOTH the header AND the steps, not just one or the other.
    """
    lines = text.split('\n')
    sections = []
    current_header = filename.replace('.txt', '').replace('_', ' ')
    current_lines = []

    def flush(header, lines):
        content = '\n'.join(lines).strip()
        if len(content) > 30:
            sections.append((header, content))

    for line in lines:
        stripped = line.strip()
        # Detect section headers
        is_h2 = stripped.startswith('==') and stripped.endswith('==') and not stripped.startswith('===')
        is_h1 = stripped.startswith('# ') and len(stripped) < 100
        is_semi = stripped.startswith(';') and len(stripped) < 100

        if (is_h2 or is_h1 or is_semi) and current_lines:
            flush(current_header, current_lines)
            current_lines = []
            current_header = stripped.strip('#=; ').strip()
        else:
            current_lines.append(line)

    flush(current_header, current_lines)
    return sections

def section_to_chunks(header, content, max_words=200):
    """
    Convert a section to chunks.
    Every chunk carries the section header — so context is never lost.
    max_words=200 gives more context than before (was 150).
    """
    words = content.split()
    if len(words) <= max_words:
        # Section fits in one chunk — keep it whole
        return [f"[Topic: {header}]\n{content}"]

    # Section too long — split but carry header
    chunks = []
    for i in range(0, len(words), max_words - 20):  # 20 word overlap
        chunk_words = words[i:i + max_words]
        chunks.append(f"[Topic: {header}]\n{' '.join(chunk_words)}")
    return chunks

def build_smart_chunks(data_dir='data/raw'):
    all_chunks = []

    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith('.txt'):
            continue

        with open(os.path.join(data_dir, fname), 'r', errors='ignore') as f:
            text = f.read()

        sections = parse_mediawiki(text, fname)

        for header, content in sections:
            sub_chunks = section_to_chunks(header, content, max_words=200)
            for i, chunk_text in enumerate(sub_chunks):
                all_chunks.append({
                    'chunk_id': f"{fname}__{header[:40]}__{i}",
                    'source': fname,
                    'header': header,
                    'text': chunk_text
                })

    return all_chunks

if __name__ == '__main__':
    chunks = build_smart_chunks()
    print(f"Total chunks: {len(chunks)}")

    # Verify bhairav account creation is properly captured
    print("\n--- Bhairav account creation chunks ---")
    for c in chunks:
        if 'bhairav account' in c['header'].lower() or \
           'creating accounts in bhairav' in c['header'].lower():
            print(f"\nSource: {c['source']}")
            print(f"Header: {c['header']}")
            print(f"Text preview: {c['text'][:300]}")
            print("---")

    os.makedirs('data/chunks', exist_ok=True)
    with open('data/chunks/chunks_smart.json', 'w') as f:
        json.dump(chunks, f)
    print(f"\nSaved to data/chunks/chunks_smart.json")
