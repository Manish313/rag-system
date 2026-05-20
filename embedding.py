from sentence_transformers import SentenceTransformer

# 🔥 768-dimension model
embedding_model = SentenceTransformer("all-mpnet-base-v2")


def embed_chunks(chunks, file_name):
    texts = [c["text"] for c in chunks]

    # ✅ batch + fast
    embeddings = embedding_model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False
    ).tolist()

    vectors = []

    for i, emb in enumerate(embeddings):
        vectors.append({
            "id": f"{file_name}-chunk-{i}",
            "values": emb,  # ✅ already 768
            "metadata": {
                "file": file_name,
                "chunk": i,
                "text": texts[i],
                "tokenCount": len(texts[i].split())
            }
        })

    return vectors