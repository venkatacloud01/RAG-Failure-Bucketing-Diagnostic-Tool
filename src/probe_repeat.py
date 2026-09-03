# probe_repeat.py -- python -m src.probe_repeat
from src.failure_inject import _get_index

index = _get_index()
retriever = index.as_retriever(similarity_top_k=1)
q = "How many days notice do I need for vacation?"

for i in range(5):
    nodes = retriever.retrieve(q)
    text = nodes[0].node.text
    effective_date = "2023" if "2023" in text else ("2025" if "2025" in text else "unknown")
    print(f"run {i+1}: {effective_date} (score={nodes[0].score:.3f})")