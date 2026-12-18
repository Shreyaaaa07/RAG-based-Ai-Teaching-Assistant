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
top_idx = similarities.argsort()[::-1][:TOP_K]
new_df = df.loc[top_idx]

# Show the matches
for idx in top_idx:
    print(f"\nScore: {similarities[idx]:.3f}")
    print(f"File: {df.loc[idx, 'source_file']}")
    print(df.loc[idx, "text"])

# Build the prompt from only the top matches
prompt = f"The user asked this question: {incoming_query}\n\nRelevant video chunks:\n"
for index, item in new_df.iterrows():
    prompt += (
        f"{item['title']} (video {item['number']}), "
        f"{item['start']}s-{item['end']}s: {item['text']}\n"
    )

print("\n----- PROMPT -----")
print(prompt)
