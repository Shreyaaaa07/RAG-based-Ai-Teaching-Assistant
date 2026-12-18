import os
import json
from pyexpat import model
from more_itertools import flatten
import requests
import numpy as np
import pandas as pd
import joblib

# ---------- Settings ----------
OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL_NAME = "bge-m3"
TEST_MODE = True   # True = process only the first JSON file. Set to False to process all files.
BATCH_SIZE = 32    # how many chunks to embed per request
TOP_K = 3          # how many best matching chunks to show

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


def cosine_similarity(matrix, query_vec):
    """Cosine similarity between every row of `matrix` and one query vector."""
    matrix = np.asarray(matrix, dtype=float)
    query_vec = np.asarray(query_vec, dtype=float)
    return matrix @ query_vec / (
        np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vec)
    )


# ---------- Main ----------
def main():
    json_files = [f for f in os.listdir(JSON_DIR) if f.endswith(".json")]
    print("Found files:", json_files)

    if TEST_MODE:
        json_files = json_files[:1]
        print("TEST_MODE is on, processing only:", json_files)

    all_results = []
    chunk_id = 0

    # ----- 1. Create embeddings for every chunk -----
    for file_name in json_files:
        path = os.path.join(JSON_DIR, file_name)
        chunks = load_chunks(path)
        print(f"{file_name}: {len(chunks)} chunks")

        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            texts = [c["text"] for c in batch]
            vectors = create_embedding(texts)

            for chunk, vector in zip(batch, vectors):
                item = dict(chunk)
                item["chunk_id"] = chunk_id
                item["source_file"] = file_name
                item["embedding"] = vector
                all_results.append(item)
                chunk_id += 1

            print(f"  embedded {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)}")

    # ----- 2. Save embeddings -----
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False)
    print(f"Saved {len(all_results)} embeddings to {OUTPUT_FILE}")

    # ----- 3. Ask a question and search -----
    df = pd.DataFrame.from_records(all_results)
    #save this dataframe
    joblib.dump(df, "embeddings.joblib")

    incoming_query = input("\nAsk a Question: ")
    question_embedding = create_embedding([incoming_query])[0]
    lengths = df["embedding"].apply(lambda e: len(e) if hasattr(e, "__len__") else -1)
    print(lengths.value_counts())
    print(df[lengths != 1024][["source_file", "embedding"]].head())

    similarities = cosine_similarity(
        np.vstack(df["embedding"].values),
        question_embedding
    )
    print(similarities)
    print(similarities.argsort()[::-1][0:3])
    print(f"Max index: {similarities.argmax()}")
    max_idx = similarities.argmax()
    new_df = df.loc[max_idx]
    print(new_df[["title", "number", "text"]])

    top_idx = similarities.argsort()[::-1][:TOP_K]
    

    for idx in top_idx:
        print(f"\nScore: {similarities[idx]:.3f}")
        print(f"File: {df.loc[idx, 'source_file']}")
        print(df.loc[idx, "text"])


if __name__ == "__main__":
    main()