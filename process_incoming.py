import json
import pandas as pd
from reads_chunks import create_embedding, cosine_similarity, OUTPUT_FILE, TOP_K
import numpy as np
import requests

# Load the saved embeddings (created by running reads_chunks.py once)
with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
    df = pd.DataFrame.from_records(json.load(f))

incoming_query = input("\nAsk a Question: ")
question_embedding = create_embedding([incoming_query])[0]

similarities = cosine_similarity(
    np.vstack(df["embedding"].values),
    question_embedding
)

top_idx = similarities.argsort()[::-1][:TOP_K]

for idx in top_idx:
    print(f"\nScore: {similarities[idx]:.3f}")
    print(f"File: {df.loc[idx, 'source_file']}")
    print(df.loc[idx, "text"])

    for index, item in df.iterrows():
        print(index, item["title"], item["number"], item["text"],item["start"],item["end"])
