import json
import re
import numpy as np
import pandas as pd
import requests
from reads_chunks import create_embedding, cosine_similarity, OUTPUT_FILE, TOP_K


def inference(prompt, model="deepseek-r1"):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
        },
    )
    response = r.json()
    answer = response["response"]
    # remove deepseek-r1's reasoning block
    return re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()


# Load the saved embeddings (created by running reads_chunks.py once)
with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
    df = pd.DataFrame.from_records(json.load(f))

incoming_query = input("\nAsk a Question: ")
question_embedding = create_embedding([incoming_query])[0]

similarities = cosine_similarity(
    np.vstack(df["embedding"].values),
    question_embedding,
)

top_idx = similarities.argsort()[::-1][:TOP_K]
new_df = df.loc[top_idx]

# Show the matches
for idx in top_idx:
    print(f"\nScore: {similarities[idx]:.3f}")
    print(f"File: {df.loc[idx, 'source_file']}")
    print(df.loc[idx, "text"])

# Build the prompt from only the top matches
prompt = f'''I am teaching web development using my web development course. Here are video subtitle chunks containing the video title, video number, start time in seconds, end time in seconds, and the text at that time:

{new_df[["title", "number", "source_file", "start", "end", "text"]].to_json()}

---------------------------------
"{incoming_query}"
The user asked this question related to the video chunks. Answer in a human way, telling the user in which video and at what time the topic is taught, and guide them to that video. If the question is unrelated to the course, say you can only answer questions about this course.
'''

with open("prompt.txt", "w", encoding="utf-8") as f:
    f.write(prompt)
response = inference(prompt)
print(inference(prompt))

print("\n----- ANSWER -----")
print(inference(prompt))