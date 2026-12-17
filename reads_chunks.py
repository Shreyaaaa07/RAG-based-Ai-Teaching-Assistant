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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_DIR = os.path.join(
    BASE_DIR,
    "New folder",
    "1756357609573-rag-based-ai-7",
    "rag-based-ai-9773055bf56a74ad69a449d83ccde5c31f3d2e31",
    "jsons",
)

for json_file in os.listdir(JSON_DIR):
    with open(os.path.join(JSON_DIR, json_file), "r", encoding="utf-8") as f:
        content = json.load(f)
    for chunk in content["chunks"]:
        print(chunk)
    break   # remove once your test works, to process all files