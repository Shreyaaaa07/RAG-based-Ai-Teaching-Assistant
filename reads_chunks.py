import requests

requests.post("http://localhost:11434/api/embeddings", json ={
    "model": "bge-m3",
    "prompt": "What is the capital of France?"

})