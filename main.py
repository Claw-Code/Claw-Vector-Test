import os
import chromadb
from sentence_transformers import SentenceTransformer
from collections import defaultdict
import time

# Setup Chroma
print("🚀 Initializing ChromaDB...")
client = chromadb.PersistentClient(path="./game_vector_db")
collection = client.get_or_create_collection(name="game_repo")

# Clear existing collection for fresh indexing
print("🗑️ Clearing existing collection...")
try:
    existing_count = collection.count()
    if existing_count > 0:
        print(f"   Found {existing_count} existing documents, clearing...")
        # Get all existing IDs and delete them
        existing_data = collection.get()
        if existing_data['ids']:
            collection.delete(ids=existing_data['ids'])
        print("   ✅ Collection cleared")
    else:
        print("   Collection is already empty")
except Exception as e:
    print(f"   ⚠️ Warning: {e}")

# Embedding model
print("🤖 Loading sentence transformer model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print(f"   ✅ Model loaded: {embedder.get_sentence_embedding_dimension()} dimensions")

# Helper to chunk files
def chunk_text(text, max_lines=30):
    lines = text.split("\n")
    chunks = []
    for i in range(0, len(lines), max_lines):
        chunk = "\n".join(lines[i:i+max_lines])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

# Statistics tracking
stats = {
    'total_files': 0,
    'processed_files': 0,
    'skipped_files': 0,
    'total_chunks': 0,
    'file_types': defaultdict(int),
    'all_file_types': defaultdict(int),  # Track ALL file types found
    'files_by_type': defaultdict(list),
    'skipped_files_by_type': defaultdict(list),
    'chunk_sizes': [],
    'largest_file': {'name': '', 'size': 0, 'chunks': 0},
    'errors': [],
    'empty_files': []
}

# Walk the repo and index code
repo_path = "./endless-runner"
doc_id = 0
start_time = time.time()

print(f"\n📁 Scanning repository: {repo_path}")

# First pass: count files and gather stats
if not os.path.exists(repo_path):
    print(f"❌ Error: Repository path '{repo_path}' does not exist!")
    exit(1)

# First pass: count files and gather stats
if not os.path.exists(repo_path):
    print(f"❌ Error: Repository path '{repo_path}' does not exist!")
    exit(1)

print("📊 Analyzing repository structure...")

# Define which extensions to process
PROCESS_EXTENSIONS = (".js", ".ts", ".tsx", ".json", ".md", ".py", ".css", ".html", ".jsx", ".vue", ".scss", ".less")

for root, _, files in os.walk(repo_path):
    for file in files:
        stats['total_files'] += 1
        file_path = os.path.join(root, file)
        relative_path = os.path.relpath(file_path, repo_path)
        ext = os.path.splitext(file)[1].lower()
        
        # Track ALL file types
        stats['all_file_types'][ext if ext else 'no_extension'] += 1
        
        if file.endswith(PROCESS_EXTENSIONS):
            stats['file_types'][ext] += 1
            stats['files_by_type'][ext].append(relative_path)
        else:
            stats['skipped_files'] += 1
            stats['skipped_files_by_type'][ext if ext else 'no_extension'].append(relative_path)

print(f"   📈 Total files found: {stats['total_files']}")
print(f"   🎯 Files to process: {sum(stats['file_types'].values())}")
print(f"   ⏭️  Files to skip: {stats['skipped_files']}")

# Display ALL file type breakdown
print("\n📋 ALL File types found:")
for ext, count in sorted(stats['all_file_types'].items(), key=lambda x: x[1], reverse=True):
    will_process = ext in [pe.replace('.', '') for pe in PROCESS_EXTENSIONS] or any(pe.endswith(ext) for pe in PROCESS_EXTENSIONS if ext != 'no_extension')
    status = "✅ WILL PROCESS" if will_process else "⏭️  WILL SKIP"
    print(f"   • {ext:15}: {count:3} files - {status}")

# Show some examples of skipped files
if stats['skipped_files'] > 0:
    print(f"\n🔍 SKIPPED FILES EXAMPLES:")
    shown_types = 0
    for ext, files in stats['skipped_files_by_type'].items():
        if shown_types >= 5:  # Limit to 5 types
            break
        print(f"   {ext}: {files[:3]}")  # Show first 3 files of each type
        if len(files) > 3:
            print(f"       ... and {len(files) - 3} more {ext} files")
        shown_types += 1

# Display file type breakdown for processing
print(f"\n📋 Files TO BE PROCESSED:")
for ext, count in sorted(stats['file_types'].items()):
    print(f"   • {ext}: {count} files")

print(f"\n🔄 Starting indexing process...")
print("=" * 60)

# Second pass: process and index files
for root, _, files in os.walk(repo_path):
    for file in files:
        if file.endswith(PROCESS_EXTENSIONS):
            file_path = os.path.join(root, file)
            relative_path = os.path.relpath(file_path, repo_path)
            
            try:
                print(f"📄 Processing: {relative_path}")
                
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                
                file_size = len(content)
                
                # Check for empty or whitespace-only files
                if not content.strip():
                    stats['empty_files'].append(relative_path)
                    print(f"   ⚠️ Empty file, skipping")
                    continue
                
                chunks = chunk_text(content)
                chunk_count = len(chunks)
                
                if chunk_count == 0:
                    stats['empty_files'].append(relative_path)
                    print(f"   ⚠️ No content chunks created (empty file?)")
                    continue
                
                # Track largest file
                if file_size > stats['largest_file']['size']:
                    stats['largest_file'] = {
                        'name': relative_path,
                        'size': file_size,
                        'chunks': chunk_count
                    }
                
                print(f"   📊 Size: {file_size:,} chars → {chunk_count} chunks")
                
                # Process chunks with progress
                for i, chunk in enumerate(chunks):
                    chunk_size = len(chunk)
                    stats['chunk_sizes'].append(chunk_size)
                    
                    # Generate embedding
                    embedding = embedder.encode(chunk).tolist()
                    
                    # Add to collection
                    collection.add(
                        ids=[f"doc_{doc_id}"],
                        documents=[chunk],
                        metadatas=[{
                            "file": file_path,
                            "relative_path": relative_path,
                            "file_type": os.path.splitext(file)[1].lower(),
                            "chunk_index": i,
                            "chunk_size": chunk_size,
                            "total_chunks_in_file": chunk_count
                        }],
                        embeddings=[embedding]
                    )
                    doc_id += 1
                    
                    # Progress indicator for large files
                    if chunk_count > 5:
                        print(f"   └── Chunk {i+1}/{chunk_count} processed", end="\r")
                
                if chunk_count > 5:
                    print()  # New line after progress
                
                stats['processed_files'] += 1
                stats['total_chunks'] += chunk_count
                
                print(f"   ✅ Added {chunk_count} chunks (Total: {stats['total_chunks']})")
                
            except Exception as e:
                error_msg = f"Error processing {relative_path}: {str(e)}"
                stats['errors'].append(error_msg)
                print(f"   ❌ {error_msg}")

# Final statistics
end_time = time.time()
processing_time = end_time - start_time

print("\n" + "=" * 60)
print("🎉 INDEXING COMPLETE!")
print("=" * 60)

# Vector database insights
print(f"\n📊 VECTOR DATABASE INSIGHTS:")
print(f"   🗃️  Total vectors added: {stats['total_chunks']:,}")
print(f"   📁 Files processed: {stats['processed_files']}/{stats['total_files']}")
print(f"   ⏱️  Processing time: {processing_time:.2f} seconds")
print(f"   🚀 Average speed: {stats['total_chunks']/processing_time:.1f} chunks/second")

# Verify collection
collection_count = collection.count()
print(f"   ✅ Collection verification: {collection_count:,} documents in ChromaDB")

if collection_count != stats['total_chunks']:
    print(f"   ⚠️  WARNING: Mismatch between expected ({stats['total_chunks']}) and actual ({collection_count}) count!")

# Embedding insights
embedding_dim = len(embedder.encode("test").tolist())
total_embedding_size = collection_count * embedding_dim * 4  # 4 bytes per float32
print(f"   🧮 Embedding dimensions: {embedding_dim}")
print(f"   💾 Estimated embedding storage: {total_embedding_size / (1024*1024):.2f} MB")

# File type breakdown
print(f"\n📁 FILES BY TYPE:")
for ext, count in sorted(stats['file_types'].items()):
    percentage = (count / stats['processed_files']) * 100 if stats['processed_files'] > 0 else 0
    print(f"   • {ext:6}: {count:3} files ({percentage:5.1f}%)")

# Chunk size analysis
if stats['chunk_sizes']:
    avg_chunk_size = sum(stats['chunk_sizes']) / len(stats['chunk_sizes'])
    min_chunk_size = min(stats['chunk_sizes'])
    max_chunk_size = max(stats['chunk_sizes'])
    
    print(f"\n📏 CHUNK SIZE ANALYSIS:")
    print(f"   📊 Average chunk size: {avg_chunk_size:.0f} characters")
    print(f"   🔽 Smallest chunk: {min_chunk_size:,} characters")
    print(f"   🔼 Largest chunk: {max_chunk_size:,} characters")

# Largest file info
if stats['largest_file']['name']:
    print(f"\n📋 LARGEST FILE:")
    print(f"   📄 File: {stats['largest_file']['name']}")
    print(f"   📊 Size: {stats['largest_file']['size']:,} characters")
    print(f"   🧩 Chunks: {stats['largest_file']['chunks']}")

# Error summary
if stats['errors']:
    print(f"\n❌ ERRORS ENCOUNTERED ({len(stats['errors'])}):")
    for error in stats['errors'][:5]:  # Show first 5 errors
        print(f"   • {error}")
    if len(stats['errors']) > 5:
        print(f"   ... and {len(stats['errors']) - 5} more errors")

# Empty files summary
if stats['empty_files']:
    print(f"\n📭 EMPTY FILES SKIPPED ({len(stats['empty_files'])}):")
    for empty_file in stats['empty_files'][:5]:  # Show first 5 empty files
        print(f"   • {empty_file}")
    if len(stats['empty_files']) > 5:
        print(f"   ... and {len(stats['empty_files']) - 5} more empty files")

# Show skipped file types summary
if stats['skipped_files'] > 0:
    print(f"\n⏭️  SKIPPED FILE TYPES ({stats['skipped_files']} files):")
    for ext, files in sorted(stats['skipped_files_by_type'].items(), key=lambda x: len(x[1]), reverse=True):
        if len(files) > 0:
            print(f"   • {ext:15}: {len(files):3} files")
    
    print(f"\n💡 TO PROCESS MORE FILES:")
    print(f"   Add extensions to PROCESS_EXTENSIONS in the script:")
    most_common_skipped = sorted(stats['skipped_files_by_type'].items(), key=lambda x: len(x[1]), reverse=True)[:3]
    for ext, files in most_common_skipped:
        if ext != 'no_extension' and len(files) > 2:
            print(f"   • Add '{ext}' to process {len(files)} more files")

# Repository health check
print(f"\n🏥 REPOSITORY HEALTH CHECK:")
success_rate = (stats['processed_files'] / (stats['processed_files'] + len(stats['errors']) + len(stats['empty_files']))) * 100 if (stats['processed_files'] + len(stats['errors']) + len(stats['empty_files'])) > 0 else 0
print(f"   ✅ Processing success rate: {success_rate:.1f}%")
file_coverage = (sum(stats['file_types'].values()) / stats['total_files']) * 100 if stats['total_files'] > 0 else 0
print(f"   📊 File type coverage: {file_coverage:.1f}% ({sum(stats['file_types'].values())}/{stats['total_files']} files)")

if stats['total_chunks'] > 1000:
    print(f"   🎯 Large repository detected - excellent for RAG!")
elif stats['total_chunks'] > 100:
    print(f"   👍 Medium repository - good for RAG")
else:
    print(f"   ⚠️  Small repository - consider adding more code files")

print(f"\n🔍 SEARCH RECOMMENDATIONS:")
print(f"   • Use semantic queries like 'player movement', 'enemy spawning'")
print(f"   • Try technical searches: 'collision detection', 'game loop'")
print(f"   • Ask about specific features in your game")

print(f"\n✅ Ready for RAG queries! Use your Node.js script to search the database.")
