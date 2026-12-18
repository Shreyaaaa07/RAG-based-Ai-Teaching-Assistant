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
    [question_embedding]).flatten(
)
print(similarities)
yop_results = 5 

top_idx = similarities.argsort()[::-1][:TOP_K]
top_idx = similarities.argsort()[::-1][:TOP_K]
new_df = df.loc[top_idx]

# Show the matches
for idx in top_idx:
    print(f"\nScore: {similarities[idx]:.3f}")
    print(f"File: {df.loc[idx, 'source_file']}")
    print(df.loc[idx, "text"])

# Build the prompt from only the top matches
prompt = f'''I am teaching web development using web devlopment course. Here are video subtitle chunks containing video title,video number, start time in seconds, end time in seconds, and the text at that time:

{new_df.to_json()}
----------------------------------


{incoming_query}user asked the question related to the video chunks, you have to answers where and how much content is taught in which  (in which video and at what timestamp) and guide the user to go to that particular video, If users asks unrelated question, tell him that you can only answers quuestions related to the course
'''

with open("prompt.txt", "w") as f:
    f.write(prompt)
for index, item in new_df.iterrows():
    prompt += (
        f"{item['title']} (video {item['number']}), "
        f"{item['start']}s-{item['end']}s: {item['text']}\n"
    )

print("\n----- PROMPT -----")
print(prompt)
