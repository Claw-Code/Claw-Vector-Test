# ChromaDB Export Script
# Run this to export your ChromaDB to JSON format for Node.js usage

import chromadb
import json
import os
import time

def export_chromadb():
    try:
        print("🚀 Starting ChromaDB export...")
        
        # Connect to ChromaDB
        client = chromadb.PersistentClient(path="./game_vector_db")
        print("✅ Connected to ChromaDB")
        
        # Get the collection
        collection = client.get_collection(name="game_repo")
        print("✅ Found 'game_repo' collection")
        
        # Check collection info
        count = collection.count()
        print(f"📊 Collection contains {count} documents")
        
        if count == 0:
            print("❌ No documents found in collection")
            print("💡 Make sure your Python indexing script ran successfully")
            return False
        
        # Get all data (only valid include items)
        print("🔄 Retrieving all documents...")
        results = collection.get(include=["documents", "embeddings", "metadatas"])
        
        # Verify data
        num_docs = len(results.get('documents', []))
        num_embs = len(results.get('embeddings', []))
        num_metas = len(results.get('metadatas', []))
        num_ids = len(results.get('ids', []))
        
        print(f"📄 Retrieved data:")
        print(f"   📋 Documents: {num_docs}")
        print(f"   🧮 Embeddings: {num_embs}")
        print(f"   📁 Metadatas: {num_metas}")
        print(f"   🆔 IDs: {num_ids}")
        
        if not all([num_docs, num_embs, num_metas, num_ids]):
            print("❌ Missing data in collection results")
            return False
        
        # Embedding dimensions
        embedding_dim = len(results['embeddings'][0]) if num_embs > 0 else 0
        print(f"   🔢 Embedding dimensions: {embedding_dim}")
        embeddings_as_lists = [emb.tolist() if hasattr(emb, "tolist") else emb for emb in results['embeddings']]

        export_data = {
            "ids": results["ids"],
            "documents": results["documents"], 
            "metadatas": results["metadatas"],
            "embeddings": embeddings_as_lists,
            "export_info": {
                "total_documents": num_docs,
                "embedding_dimensions": embedding_dim,
                "export_timestamp": time.ctime(os.path.getmtime("./game_vector_db")),
                "source": "ChromaDB Python export"
            }
        }    
        # Prepare export data
        # export_data = {
        #     "ids": results["ids"],
        #     "documents": results["documents"], 
        #     "metadatas": results["metadatas"],
        #     "embeddings": results["embeddings"],
        #     "export_info": {
        #         "total_documents": num_docs,
        #         "embedding_dimensions": embedding_dim,
        #         "export_timestamp": time.ctime(os.path.getmtime("./game_vector_db")),
        #         "source": "ChromaDB Python export"
        #     }
        # }
        
        # Export to JSON
        output_file = "chromadb_export.json"
        print(f"💾 Writing to JSON file: {output_file}")
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        # File info
        file_size = os.path.getsize(output_file)
        file_size_mb = file_size / (1024 * 1024)
        
        print(f"✅ Export completed successfully!")
        print(f"📊 Export summary:")
        print(f"   📄 File: {output_file}")
        print(f"   📏 Size: {file_size_mb:.2f} MB ({file_size:,} bytes)")
        print(f"   📋 Documents: {num_docs:,}")
        print(f"   🧮 Embeddings: {embedding_dim}D vectors")
        
        # Sample data preview
        if results['documents']:
            sample_doc = results['documents'][0]
            sample_doc_preview = sample_doc[:200] + "..." if len(sample_doc) > 200 else sample_doc
            sample_meta = results['metadatas'][0] if results['metadatas'] else {}
            print(f"\n🔍 Sample document preview:")
            print(f"   📄 Content: {sample_doc_preview}")
            print(f"   📁 File: {sample_meta.get('file', 'Unknown')}")
        
        print(f"\n🎯 Next steps:")
        print(f"   1. Run: node test.js")
        print(f"   2. The script will automatically detect and load {output_file}")
        print(f"   3. Start querying your game repository!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during export: {e}")
        print(f"💡 Troubleshooting:")
        print(f"   • Make sure ./game_vector_db exists")
        print(f"   • Verify your Python indexing script completed successfully")
        print(f"   • Check that 'game_repo' collection was created")
        return False

if __name__ == "__main__":
    success = export_chromadb()
    if success:
        print("\n🎉 Ready for Node.js RAG workflow!")
    else:
        print("\n❌ Export failed. Check the errors above.")
