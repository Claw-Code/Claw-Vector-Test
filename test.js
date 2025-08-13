import { ChromaClient } from "chromadb";
import fs from "fs";
import path from "path";
import OpenAI from "openai"; // or your embedding model

// 1. Init Chroma
const client = new ChromaClient({ path: "./chroma" });
const collection = await client.getOrCreateCollection({ name: "game_repo" });

// 2. Load files into DB (test data)
function chunkText(text, maxLines = 30) {
  const lines = text.split("\n");
  const chunks = [];
  for (let i = 0; i < lines.length; i += maxLines) {
    const chunk = lines.slice(i, i + maxLines).join("\n").trim();
    if (chunk) chunks.push(chunk);
  }
  return chunks;
}

const repoPath = "./my-game-repo";
let idCounter = 0;

for (const fileName of fs.readdirSync(repoPath)) {
  const filePath = path.join(repoPath, fileName);
  if (fileName.endsWith(".js") || fileName.endsWith(".ts") || fileName.endsWith(".tsx")) {
    const content = fs.readFileSync(filePath, "utf8");
    const chunks = chunkText(content);

    for (const chunk of chunks) {
      // Embedding call (using OpenAI example)
      const embeddingResp = await new OpenAI({ apiKey: process.env.OPENAI_API_KEY }).embeddings.create({
        model: "text-embedding-3-small",
        input: chunk
      });

      const vector = embeddingResp.data[0].embedding;

      await collection.add({
        ids: [`doc_${idCounter++}`],
        embeddings: [vector],
        documents: [chunk],
        metadatas: [{ file: filePath }]
      });
    }
  }
}
console.log("✅ Repo indexed");

// 3. Search the DB
async function searchCode(query) {
  const embeddingResp = await new OpenAI({ apiKey: process.env.OPENAI_API_KEY }).embeddings.create({
    model: "text-embedding-3-small",
    input: query
  });

  const vector = embeddingResp.data[0].embedding;
  const results = await collection.query({
    queryEmbeddings: [vector],
    nResults: 5
  });

  console.log("🔍 Query Results:");
  console.log(results.documents[0]);
}

// Test it
await searchCode("How does enemy spawning work?");
