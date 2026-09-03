"""
Dev utility — not part of the shipped tool, just for sanity-checking what
actually landed in Chroma after src/ingest.py runs.

Run: python -m src.inspect_chroma
"""
import chromadb

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "rag_failure_diagnostic"

client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_collection(COLLECTION_NAME)

print(f"Total chunks indexed: {collection.count()}")
print()

# Pull everything back (fine at this small scale) so you can eyeball
# metadata and text together.
result = collection.get(include=["documents", "metadatas"])

for chunk_id, text, metadata in zip(
    result["ids"], result["documents"], result["metadatas"]
):
    print(f"id: {chunk_id}")
    print(f"  date metadata: {metadata.get('date')}")
    print(f"  file: {metadata.get('file_name')}")
    print(f"  text preview: {text[:120].replace(chr(10), ' ')}...")
    print()
