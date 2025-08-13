import requests
OPENROUTER_API_KEY = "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"

def search_code(query, top_k=5):
    query_embedding = embedder.encode(query).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    return [doc for doc in results["documents"][0]]

def ask_llm(query):
    relevant_chunks = search_code(query, top_k=5)
    context = "\n\n".join(relevant_chunks)

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }
    data = {
        "model": "anthropic/claude-3.5-sonnet",
        "messages": [
            {"role": "system", "content": "You are an AI assistant that answers questions about the provided game code."},
            {"role": "system", "content": f"Relevant code snippets:\n{context}"},
            {"role": "user", "content": query}
        ]
    }
    resp = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=data)
    return resp.json()["choices"][0]["message"]["content"]

print(ask_llm("How does enemy spawning work?"))
