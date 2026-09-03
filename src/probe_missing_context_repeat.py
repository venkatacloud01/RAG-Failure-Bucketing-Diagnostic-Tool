# probe_missing_context_repeat.py -- python -m src.probe_missing_context_repeat
from src.failure_inject import _get_index

index = _get_index()
retriever = index.as_retriever(similarity_top_k=1)
q = "remote work eligibility and revocation policy"

for i in range(5):
    nodes = retriever.retrieve(q)
    text = nodes[0].node.text
    has_elig = "eligib" in text.lower()
    has_revoke = "revok" in text.lower() or "30 days notice" in text.lower()
    print(f"run {i+1}: score={nodes[0].score:.3f} eligibility={has_elig} revocation={has_revoke}")