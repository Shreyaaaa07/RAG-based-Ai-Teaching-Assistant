import os
import json
import requests
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ---------- Settings ----------
OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL_NAME = "bge-m3"
TEST_MODE = True   # True = process only the first JSON file. Set to False to process all files.
BATCH_SIZE = 32    # how many chunks to embed per request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_DIR = os.path.join(
    BASE_DIR,
    "New folder",
    "1756357609573-rag-based-ai-7",
    "rag-based-ai-9773055bf56a74ad69a449d83ccde5c31f3d2e31",
    "jsons",
)
OUTPUT_FILE = os.path.join(BASE_DIR, "embeddings.json")


# ---------- Embedding function ----------
def create_embedding(text_list):
    """Send a list of texts to Ollama and return a list of vectors."""
    response = requests.post(
        OLLAMA_URL,
        json={"model": MODEL_NAME, "input": text_list},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["embeddings"]


# ---------- Helpers ----------
def load_chunks(path):
    """Load chunks from a JSON file (list, or dict with a 'chunks' key)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("chunks", [])
    return data


# ---------- Main ----------
def main():
    json_files = [f for f in os.listdir(JSON_DIR) if f.endswith(".json")]
    print("Found files:", json_files)

    if TEST_MODE:
        json_files = json_files[:1]
        print("TEST_MODE is on, processing only:", json_files)

    all_results = []
    chunk_id = 0

    for file_name in json_files:
        path = os.path.join(JSON_DIR, file_name)
        chunks = load_chunks(path)
        print(f"{file_name}: {len(chunks)} chunks")
        print(f"  embedding chunks in batches of {json_files[0]}...")

        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            texts = [c["text"] for c in batch]
            vectors = create_embedding(texts)

            for chunk, vector in zip(batch, vectors):
                item = dict(chunk)            # keep title, start, end, etc.
                item["chunk_id"] = chunk_id
                item["source_file"] = file_name
                item["embedding"] = vector
                all_results.append(item)
                chunk_id += 1
                break  # Remove this break if you want to process all chunks in the batch
            # print(all_results)


            df    # ---------- Search ----------
    df = pd.DataFrame.from_records(all_results)

    incoming_query = input("Ask a Question: ")
    question_embedding = create_embedding([incoming_query])[0]

    # compare the question with every chunk embedding
    similarities = cosine_similarity(
        np.vstack(df["embedding"].values), [question_embedding]
    ).flatten()

    top_k = 3
    top_idx = similarities.argsort()[::-1][:top_k]
    results = df.loc[top_idx]

    for idx in top_idx:
        print(f"\nScore: {similarities[idx]:.3f}")
        print(df.loc[idx, "text"])

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False)

    print(f"Saved {len(all_results)} embeddings to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()