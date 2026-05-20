import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from extractor import extract_text
from chunking import chunk_text
from embedding import embed_chunks
from pinecone_client import upsert_vectors

DATA_PATH = "data/"
MAX_WORKERS = 1
BATCH_SIZE = 20

def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}")

def process_file(file_path):
    start_time = time.time()
    file_name = os.path.basename(file_path)
    
    # Per-file log buffer
    logs = [f"Started processing: {file_name}"]

    try:
        text = extract_text(file_path)
        if not text.strip():
            logs.append("No text found")
            print("\n".join([f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {l}" for l in logs]))
            return 0

        chunks = chunk_text(text)
        logs.append(f"{len(chunks)} chunks created")

        vectors = embed_chunks(chunks, file_name)
        logs.append(f"{len(vectors)} vectors created")

        # Upsert in batches
        total_inserted = 0
        for i in range(0, len(vectors), BATCH_SIZE):
            batch = vectors[i:i + BATCH_SIZE]
            upsert_vectors(batch)
            total_inserted += len(batch)

        logs.append(f"Inserted {total_inserted} vectors")
        elapsed = time.time() - start_time
        logs.append(f"Finished processing: {file_name} in {elapsed:.2f}s")

        # Print all logs at once
        print("\n".join([f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {l}" for l in logs]))
        return total_inserted

    except Exception as e:
        logs.append(f"Error: {e}")
        print("\n".join([f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {l}" for l in logs]))
        return 0

def ingest_all():
    start_time = time.time()
    log(f"Scanning folder: {DATA_PATH}")

    files = [
        os.path.join(DATA_PATH, f)
        for f in os.listdir(DATA_PATH)
        if f.endswith((".pdf", ".txt"))
    ]

    if not files:
        log("No files to process")
        return

    log(f"Found {len(files)} files. Starting ingestion with {MAX_WORKERS} workers...")

    total_vectors = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_file, f): f for f in files}
        for future in as_completed(futures):
            total_vectors += future.result()

    elapsed = time.time() - start_time
    log(f"Ingestion complete: {len(files)} files, {total_vectors} vectors inserted")
    log(f"Total time: {elapsed:.2f}s")