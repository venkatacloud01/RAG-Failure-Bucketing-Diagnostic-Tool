# probe_stale_query.py -- run from repo root: python -m src.probe_stale_query
from src.failure_inject import _get_index, run_query

candidates = [
    "What is the vacation policy?",
    "How many days notice do I need for vacation?",
    "What is the vacation carryover policy?",
    "vacation request notice period",
    # add more phrasings -- shorter/more generic queries tend to favor
    # older docs on plain similarity since they lack the newer doc's
    # specific recent-update language
]

for q in candidates:
    trace = run_query(_get_index(), q, top_k=1)
    chunk = trace.retrieved_chunks[0]
    effective_date = "2023" if "2023" in chunk.text else ("2025" if "2025" in chunk.text else "unknown")
    print(f"{effective_date:8s} | score={chunk.score:.3f} | {q!r}")