# import json

# import requests
# from torch import embedding
# import os

# def create_embedding(text):
#     r = requests.post("http://localhost:11434/api/embeddings", json ={
#         "model": "bge-m3",
#         "prompt": text
#     })
#     embedding= r.json()["embedding"]
#     return embedding

# jsons = os.listdir("jsons")
# for json_file in jsons:
#     with open(f"json/{json_file}", "r") as f:
#         content = json.load(f)
#     for chunk in content['chunks']:    
#             print(chunk)
#     break


# # a = create_embedding("What is the capital of France?")
# # print(a)
import os
import json
import requests

# ---------- Settings ----------
OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL_NAME = "bge-m3"
TEST_MODE = True  # True = process only the first JSON file. Set to False to process all files.

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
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
def create_embedding(text):
    response = requests.post(
        OLLAMA_URL,
        json={"model": MODEL_NAME, "input": text},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["embeddings"][0]


# ---------- Main ----------
def main():
    json_files = [f for f in os.listdir(JSON_DIR) if f.endswith(".json")]
    print("Found files:", json_files)

    my_dicts = []
    chunk_id = 0

    for json_file in json_files:
        with open(os.path.join(JSON_DIR, json_file), "r", encoding="utf-8") as f:
            content = json.load(f)

        for chunk in content["chunks"]:
            chunk["chunk_id"] = chunk_id
            chunk["embedding"] = create_embedding(chunk["text"])
            my_dicts.append(chunk)
            print(f"chunk {chunk_id} done, embedding length = {len(chunk['embedding'])}")
            chunk_id += 1

        if TEST_MODE:
            break   # stops after the first file while testing

    print("Total chunks:", len(my_dicts))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(my_dicts, f)
    print("Saved to", OUTPUT_FILE)


if __name__ == "__main__":
    main()