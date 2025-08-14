import OpenAI from "openai";
import fs from "fs";
import path from "path";
import sqlite3 from "sqlite3";
import readline from "readline";
const OPENROUTER_API_KEY = process.env.OPENROUTER_API_KEY || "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";
console.log(OPENROUTER_API_KEY);
class ChromaDBReader {
  constructor(dbPath = "game_vector_db") {
    this.dbPath = dbPath;
    this.documents = [];
    this.embeddings = [];
    this.metadatas = [];
    this.ids = [];
  }

  async loadFromChromaDB() {
    console.log(`📁 Loading ChromaDB from ${this.dbPath}...`);
    if (!fs.existsSync(this.dbPath)) {
      console.error(`❌ ChromaDB path ${this.dbPath} does not exist`);
      console.log("💡 Run your Python script first to create the database");
      return false;
    }

    try {
      const dbFile = path.join(this.dbPath, "chroma.sqlite3");
      if (!fs.existsSync(dbFile)) {
        console.error(`❌ ChromaDB file not found at ${dbFile}`);
        console.log("💡 Make sure your Python script completed successfully");
        return false;
      }

      console.log("🔄 Reading ChromaDB SQLite database...");
      const db = new sqlite3.Database(dbFile, sqlite3.OPEN_READONLY);
      
      try {
        const rows = await new Promise((resolve, reject) => {
          const query = `
            SELECT
              collections.name as collection_name,
              embeddings.id as doc_id,
              embeddings.embedding as embedding,
              collection_embeddings.document as document,
              collection_embeddings.metadata as metadata
            FROM collections
            JOIN embeddings ON collections.id = embeddings.collection_id
            JOIN collection_embeddings ON embeddings.id = collection_embeddings.embedding_id
            WHERE collections.name = 'game_repo'
            ORDER BY embeddings.id
          `;
          
          db.all(query, [], (err, rows) => {
            if (err) {
              reject(err);
              return;
            }
            resolve(rows);
          });
        });

        if (!rows || rows.length === 0) {
          console.log("⚠️ No documents found in 'game_repo' collection");
          console.log("💡 Make sure your Python script indexed files successfully");
          return false;
        }

        console.log(`📊 Found ${rows.length} documents in ChromaDB`);
        
        for (const [index, row] of rows.entries()) {
          try {
            // Parse embedding safely
            const embeddingBuffer = row.embedding;
            if (!(embeddingBuffer instanceof Buffer)) {
              throw new Error("Invalid embedding buffer");
            }
            const embedding = Array.from(new Float32Array(embeddingBuffer.buffer, embeddingBuffer.byteOffset, embeddingBuffer.length / 4));
            
            // Parse metadata safely
            const metadata = typeof row.metadata === 'string' ? JSON.parse(row.metadata) : row.metadata;

            this.ids.push(row.doc_id);
            this.documents.push(row.document);
            this.embeddings.push(embedding);
            this.metadatas.push(metadata);

            if ((index + 1) % 50 === 0) {
              process.stdout.write(`\r 📄 Loaded ${index + 1}/${rows.length} documents`);
            }
          } catch (parseError) {
            console.error(`\n⚠️ Error parsing row ${index}:`, parseError.message);
          }
        }
        
        console.log(`\n✅ Successfully loaded ${this.documents.length} documents with embeddings`);
        return true;
      } finally {
        db.close();
      }
    } catch (error) {
      console.error("❌ Error loading ChromaDB:", error.message);
      return await this.loadFromAlternativeFormat();
    }
  }

  async loadFromAlternativeFormat() {
    try {
      const files = fs.readdirSync(this.dbPath);
      console.log("📁 ChromaDB directory contents:", files);
      const collectionFiles = files.filter(f => f.includes('game_repo') || f.includes('collection'));
      console.log("🎯 Collection-related files:", collectionFiles);

      if (collectionFiles.length === 0) {
        console.error("❌ No recognizable ChromaDB collection files found");
        console.log("💡 Verify your Python script created the database correctly");
        return false;
      }

      console.log("⚠️ ChromaDB format not directly readable with current method");
      console.log("💡 Consider using the Python-to-JSON export method below");
      return false;
    } catch (error) {
      console.error("❌ Alternative loading method failed:", error.message);
      return false;
    }
  }

  cosineSimilarity(vecA, vecB) {
    if (!Array.isArray(vecA) || !Array.isArray(vecB) || vecA.length !== vecB.length) {
      return 0;
    }
    const dotProduct = vecA.reduce((sum, a, i) => sum + a * vecB[i], 0);
    const magnitudeA = Math.sqrt(vecA.reduce((sum, a) => sum + a * a, 0));
    const magnitudeB = Math.sqrt(vecB.reduce((sum, b) => sum + b * b, 0));
    return magnitudeA * magnitudeB === 0 ? 0 : dotProduct / (magnitudeA * magnitudeB);
  }

  async search(queryEmbedding, nResults = 5) {
    console.log("🔍 Searching pre-computed embeddings...");
    if (!this.embeddings.length) {
      console.error("❌ No embeddings loaded. Run loadFromChromaDB() first.");
      return null;
    }

    const similarities = this.embeddings.map((embedding, index) => ({
      similarity: this.cosineSimilarity(queryEmbedding, embedding),
      index
    }));

    similarities.sort((a, b) => b.similarity - a.similarity);
    const topResults = similarities.slice(0, Math.min(nResults, similarities.length));
    
    console.log(`✅ Found ${topResults.length} similar documents`);
    return {
      documents: topResults.map(result => this.documents[result.index]),
      metadatas: topResults.map(result => this.metadatas[result.index]),
      similarities: topResults.map(result => result.similarity),
      ids: topResults.map(result => this.ids[result.index])
    };
  }

  getStats() {
    return {
      totalDocuments: this.documents.length,
      embeddingDimensions: this.embeddings.length > 0 ? this.embeddings[0].length : 0,
      fileTypes: this.metadatas.reduce((acc, meta) => {
        const ext = meta?.file ? path.extname(meta.file).toLowerCase() : 'unknown';
        acc[ext] = (acc[ext] || 0) + 1;
        return acc;
      }, {}),
      uniqueFiles: new Set(this.metadatas.map(m => m?.file || 'unknown')).size
    };
  }
}

function generatePythonExportScript() {
  return `
# Run this Python script to export ChromaDB to JSON for Node.js
import chromadb
import json
client = chromadb.PersistentClient(path="./game_vector_db")
collection = client.get_collection(name="game_repo")
results = collection.get(include=["documents", "metadatas", "embeddings"])
export_data = {
    "ids": results["ids"],
    "documents": results["documents"],
    "metadatas": results["metadatas"],
    "embeddings": [e.tolist() for e in results["embeddings"]]
}
with open("chromadb_export.json", "w") as f:
    json.dump(export_data, f, indent=2)
print(f"✅ Exported {len(results['ids'])} documents to chromadb_export.json")
`;
}

async function main() {
  try {
    console.log("🚀 Starting RAG workflow with Python-created embeddings...");
    const chromaReader = new ChromaDBReader("./game_vector_db");
    const loaded = await chromaReader.loadFromChromaDB();

    if (!loaded) {
      console.log("\n💡 ALTERNATIVE: Export from Python first");
      console.log("Save this Python script as 'export_chromadb.py' and run it:");
      console.log("=" * 50);
      console.log(generatePythonExportScript());
      console.log("=" * 50);

      if (fs.existsSync("chromadb_export.json")) {
        console.log("📁 Found chromadb_export.json, loading...");
        const exportData = JSON.parse(fs.readFileSync("chromadb_export.json", "utf8"));
        chromaReader.ids = exportData.ids || [];
        chromaReader.documents = exportData.documents || [];
        chromaReader.metadatas = exportData.metadatas || [];
        chromaReader.embeddings = exportData.embeddings || [];
        console.log(`✅ Loaded ${chromaReader.documents.length} documents from JSON export`);
      } else {
        return;
      }
    }

    const stats = chromaReader.getStats();
    console.log(`\n📊 Database Statistics:`);
    console.log(` 📄 Total documents: ${stats.totalDocuments}`);
    console.log(` 🧮 Embedding dimensions: ${stats.embeddingDimensions}`);
    console.log(` 📁 Unique files: ${stats.uniqueFiles}`);
    console.log(` 📋 File types:`);
    Object.entries(stats.fileTypes).forEach(([ext, count]) => {
      console.log(` • ${ext}: ${count} chunks`);
    });

    if (!OPENROUTER_API_KEY || OPENROUTER_API_KEY === "key") {
      console.error("❌ Valid OPENROUTER_API_KEY is required");
      return;
    }

    const openrouter = new OpenAI({
      baseURL: "https://openrouter.ai/api/v1",
      apiKey: OPENROUTER_API_KEY
    });

    async function ragSearch(query, useContext = true) {
      try {
        console.log(`\n🔍 RAG Search: "${query}"`);
        console.log("⏳ Getting query embedding...");
        const embeddingResp = await openrouter.embeddings.create({
          model: "text-embedding-3-small",
          input: query
        });

        const queryEmbedding = embeddingResp.data[0].embedding;
        console.log(`✅ Got query embedding (${queryEmbedding.length} dimensions)`);

        const results = await chromaReader.search(queryEmbedding, 5);
        if (!results || results.documents.length === 0) {
          console.log("❌ No relevant code found for this query.");
          return null;
        }

        console.log("\n📋 Retrieved Code Chunks:");
        console.log("=".repeat(60));
        const relevantContext = results.documents.map((doc, index) => {
          const metadata = results.metadatas[index];
          const similarity = results.similarities[index].toFixed(3);
          const fileName = path.basename(metadata.file || 'unknown');
          
          console.log(`\n${index + 1}. 📁 ${fileName} (similarity: ${similarity})`);
          console.log(` 📍 Path: ${metadata.file || 'unknown'}`);
          console.log(" " + "-".repeat(50));
          const preview = doc.length > 300 ? doc.substring(0, 300) + "..." : doc;
          console.log(` ${preview.split('\n').join('\n ')}`);

          return {
            file: metadata.file || 'unknown',
            fileName,
            content: doc,
            similarity
          };
        });

        if (useContext) {
          await generateRAGResponse(query, relevantContext);
        }
        return results;
      } catch (error) {
        console.error("❌ RAG Search error:", error.message);
        if (error.response) {
          console.error("API Error:", error.response.data);
        }
        return null;
      }
    }

    async function generateRAGResponse(query, context) {
      try {
        console.log("\n🤖 Generating comprehensive answer...");
        const contextString = context.map((item, index) =>
          `File ${index + 1}: ${item.fileName} (relevance: ${item.similarity})\n\`\`\`\n${item.content}\n\`\`\`\n`
        ).join('\n');

        const systemPrompt = `You are an expert code analyst helping developers understand their game codebase.
Based on the provided code context from a game repository, answer the user's question comprehensively.
Context from code repository:
${contextString}
Instructions:
- Analyze the provided code chunks to answer the question thoroughly
- Reference specific files and code sections in your answer
- Explain how the code works and its purpose in detail
- If the code doesn't fully answer the question, mention what's missing
- Provide practical insights and suggestions for improvements
- Be technical but clear in your explanations
- Focus on the game development aspects`;

        const response = await openrouter.chat.completions.create({
          model: "anthropic/claude-3.5-sonnet",
          messages: [
            { role: "system", content: systemPrompt },
            { role: "user", content: query }
          ],
          max_tokens: 1500,
          temperature: 0.1
        });

        console.log("\n💡 RAG Analysis:");
        console.log("=".repeat(60));
        console.log(response.choices[0].message.content);
      } catch (error) {
        console.error("❌ Error generating RAG response:", error.message);
        console.log("📋 Retrieved context is available above for manual analysis.");
      }
    }

    async function interactiveRAG() {
      const rl = readline.createInterface({
        input: process.stdin,
        output: process.stdout
      });

      console.log("\n🎯 Interactive RAG Mode");
      console.log("Ask questions about your game code (or 'quit' to exit):");
      console.log("Examples:");
      console.log(" • 'How does enemy spawning work?'");
      console.log(" • 'Show me player movement code'");
      console.log(" • 'Explain the collision detection system'");

      const askQuestion = () => {
        rl.question('\n❓ Your question: ', async (query) => {
          if (query.toLowerCase() === 'quit' || query.toLowerCase() === 'exit') {
            rl.close();
            console.log("👋 Goodbye!");
            return;
          }

          if (query.trim()) {
            await ragSearch(query, true);
          }
          askQuestion();
        });
      };
      askQuestion();
    }

    console.log("\n🧪 Running quick test search...");
    await ragSearch("game initialization and setup", true);

    const rl = readline.createInterface({
      input: process.stdin,
      output: process.stdout
    });

    rl.question('\n❓ Enter interactive RAG mode? (y/n): ', (answer) => {
      rl.close();
      if (answer.toLowerCase() === 'y' || answer.toLowerCase() === 'yes') {
        interactiveRAG();
      } else {
        console.log("✅ RAG workflow complete!");
      }
    });
  } catch (error) {
    console.error("❌ Main error:", error.message);
    console.error("Stack trace:", error.stack);
  }
}

const args = process.argv.slice(2);
const query = args.find(arg => arg.startsWith('--query='))?.split('=')[1];
if (query) {
  console.log("🎯 Single Query Mode");
  main();
} else {
  main().catch(console.error);
}