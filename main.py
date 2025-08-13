import os
import chromadb
from sentence_transformers import SentenceTransformer

# Setup Chroma
client = chromadb.PersistentClient(path="./game_vector_db")
collection = client.get_or_create_collection(name="game_repo")

# Embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Helper to chunk files
def chunk_text(text, max_lines=30):
    lines = text.split("\n")
    for i in range(0, len(lines), max_lines):
        chunk = "\n".join(lines[i:i+max_lines])
        if chunk.strip():
            yield chunk

# Walk the repo and index code
repo_path = "./endless-runner"
doc_id = 0

for root, _, files in os.walk(repo_path):
    for file in files:
        if file.endswith((".js", ".ts", ".tsx", ".json", ".md")):  # add any needed extensions
            file_path = os.path.join(root, file)
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            for chunk in chunk_text(content):
                embedding = embedder.encode(chunk).tolist()
                collection.add(
                    ids=[f"doc_{doc_id}"],
                    documents=[chunk],
                    metadatas=[{"file": file_path}],
                    embeddings=[embedding]
                )
                doc_id += 1

print("✅ Repo indexed into vector DB")
