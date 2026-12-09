import os
from dotenv import load_dotenv, dotenv_values
import requests
import numpy as np
from pathlib import Path

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL_ENDPOINT")
CHAT_MODEL = "qwen2.5:3b"
EMBED_MODEL = "nomic-embed-text"

def embed(texts):
    r = requests.post(f"{OLLAMA_URL}/api/embed", json={
        "model":EMBED_MODEL,
        "input": texts
    })

    return np.array(r.json()["embeddings"])

def ask_llm(prompt):
    r = requests.post(f"{OLLAMA_URL}/api/chat", json={
        "model" : CHAT_MODEL, "stream" : False,
        "messages" : [{"role" : "user", "content" : prompt}]
    })
    return r.json()["message"]["content"]

chunks = []

print("[LOG] Loading And Chunking .txt Files....")

files = []

for file in Path("docs").glob("*.txt"):
    files.append(file.name)
    chunks += [
        p.strip().replace("\n",". ") for p in file.read_text(encoding="utf-8").split("\n\n") if p.strip()
    ]

def print_files():
    print("-----------------------------------------------------------")
    print("LOADED FILES :")
    for file in files:
        print(f"    -{file}")
    print("-----------------------------------------------------------")
    
print("[LOG] Starting Indexing Procedure....")

chunk_vectors = embed(chunks)

print(f"[LOG] Indexed {len(chunks)} chunks.")

# for chunk in chunks:
#     print("-----------")
#     print(chunk)
#     print("-----------")

def retrieve(query, k=3):
    q = embed([query])[0]
    scores = chunk_vectors @ q / (np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q))
    matching_chunks = [chunks[i] for i in np.argsort(scores)[::-1][:k]]
    # print("Matching Chunks\n")
    # print(matching_chunks)
    return matching_chunks

def main():
    print("""
    -----------------------------------------------------------
        Hello, I'm Pedro, Your Personal Document Assistant. 
    -----------------------------------------------------------
        Commands :
            - "/exit"  : End Chat
            - "/files" : List Loaded Files 
    -----------------------------------------------------------
    
    """)

    while True:
        query = input("Ask : ").strip()

        if query == "/exit":
            return

        if query == "/files":
            print_files()
            continue

        context = "\n\n".join(retrieve(query))
        prompt = f"""
Answer the below given Question Strictly ONLY using the Context Attached below.
If the answer is not in the context, say "I don't have information about it.".
Also if Question Contain normal conversation or just greetings like : "hi", "hello", "how are you", "good morning", etc then only reply it with greetings, otherthan that, do as described above.
Context : 
```
{context}
```

Question: "{query}"
"""

        print(f"Pedro : {ask_llm(prompt)}")

if __name__ == "__main__":
    main()
