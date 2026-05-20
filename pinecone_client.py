from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
import os

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=1536,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)

def upsert_vectors(vectors, batch_size=100):
    total = 0

    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i+batch_size]
        index.upsert(vectors=batch)

        total += len(batch)
        print(f"Inserted {total}")

    return total

def retrieve_documents(query_vector, top_k=10):
    try:
        query_result = index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True  # Include metadata (if any) in the result
        )
        return query_result['matches']  # List of documents with metadata
    except Exception as e:
        print(f"Error retrieving documents from Pinecone: {e}")
        return []