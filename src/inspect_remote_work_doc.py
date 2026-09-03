# inspect_remote_work_doc.py -- python -m src.inspect_remote_work_doc
from src.failure_inject import _get_index

index = _get_index()

# Show the chunk that's winning at top_k=1
retriever = index.as_retriever(similarity_top_k=1)
nodes = retriever.retrieve("remote work eligibility and revocation policy")
print("=== TOP CHUNK (top_k=1) ===")
print(nodes[0].node.text)
print(f"\nchar count: {len(nodes[0].node.text)}")

# Show how many total chunks exist for this doc, and their boundaries
retriever_all = index.as_retriever(similarity_top_k=10)
nodes_all = retriever_all.retrieve("remote work policy")
print(f"\n=== ALL CHUNKS RETRIEVED (top_k=10) ===")
for i, n in enumerate(nodes_all):
    preview = n.node.text[:80].replace("\n", " ")
    print(f"[{i}] score={n.score:.3f} chars={len(n.node.text)} | {preview}...")