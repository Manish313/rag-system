import re

def clean_text(text: str) -> str:
    return (
        re.sub(r"\[[^[\]]*]", "", text)
        .replace("\n\n\n", "\n\n")
        .strip()
    )

def simple_tokenize(text: str):
    # lightweight tokenizer (approximation)
    return text.split()

def simple_detokenize(tokens):
    return " ".join(tokens)

def chunk_text(text: str, chunk_size=800, overlap=150):
    text = clean_text(text)

    tokens = simple_tokenize(text)

    chunks = []
    start = 0
    idx = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))

        chunk_tokens = tokens[start:end]
        decoded = simple_detokenize(chunk_tokens)

        chunks.append({
            "text": decoded,
            "chunk_id": idx
        })

        start += chunk_size - overlap
        idx += 1

    return chunks