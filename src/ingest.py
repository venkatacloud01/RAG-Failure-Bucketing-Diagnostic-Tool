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
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.embeddings import resolve_embed_model
import chromadb

CORPUS_DIR = "data/corpus"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "rag_failure_diagnostic"

# Default SentenceSplitter chunk_size is 1024 tokens -- far too large for
# these short policy docs (most are under 700 chars / ~150 tokens), so
# multi-section docs like the remote work policy were never actually
# splitting. Small chunk_size forces section-level granularity, which is
# required for inject_missing_context to work (it needs eligibility and
# revocation to land in separate chunks). chunk_overlap kept low since
# these are short, self-contained sections rather than flowing prose.
NODE_PARSER = SentenceSplitter(chunk_size=200, chunk_overlap=20)

# TODO: swap for BAAI/bge-small-en-v1.5 via HuggingFaceEmbedding once
# sentence-transformers is confirmed working in your venv.
EMBED_MODEL = resolve_embed_model("local:BAAI/bge-small-en-v1.5")


def build_index() -> VectorStoreIndex:
    documents = SimpleDirectoryReader(CORPUS_DIR).load_data()

    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Ensure a clean slate on every rebuild -- without this, repeated runs
    # against the same persist dir silently re-insert documents on top of
    # whatever's already there (get_or_create_collection does NOT dedupe).
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection didn't exist yet -- nothing to clean, that's fine

    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=EMBED_MODEL,
        transformations=[NODE_PARSER],
    )
    return index


if __name__ == "__main__":
    idx = build_index()
    print(f"Indexed corpus from {CORPUS_DIR} into {CHROMA_DIR}/{COLLECTION_NAME}")
