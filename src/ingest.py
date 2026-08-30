"""
Day 1, hour 1-2.

Build the Chroma vector index from data/corpus/.

Build tip: make several docs in the corpus cover the SAME topic but with
different `date:` metadata (e.g. "vacation_policy_2023.md" vs
"vacation_policy_2025.md"). Without a recency filter, retrieval will
sometimes surface the stale one — that's your first reproducible retrieval
failure (see taxonomy.py -> "stale_document").
"""
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.embeddings import resolve_embed_model
import chromadb

CORPUS_DIR = "data/corpus"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "rag_failure_diagnostic"

# TODO: swap for BAAI/bge-small-en-v1.5 via HuggingFaceEmbedding once
# sentence-transformers is confirmed working in your venv.
EMBED_MODEL = resolve_embed_model("local:BAAI/bge-small-en-v1.5")


def build_index() -> VectorStoreIndex:
    documents = SimpleDirectoryReader(CORPUS_DIR).load_data()

    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=EMBED_MODEL,
    )
    return index


if __name__ == "__main__":
    idx = build_index()
    print(f"Indexed corpus from {CORPUS_DIR} into {CHROMA_DIR}/{COLLECTION_NAME}")
