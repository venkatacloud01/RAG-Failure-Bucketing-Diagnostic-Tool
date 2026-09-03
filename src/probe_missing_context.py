# probe_missing_context.py -- python -m src.probe_missing_context
"""
Finds a query that reliably retrieves only ONE of two needed sections
(eligibility vs revocation) at top_k=1, so the answer will be missing
context regardless of which section wins.

Adjust the keyword lists below to match your actual remote work policy
doc's wording -- these are guesses based on typical policy language.
"""

from src.failure_inject import _get_index

# Keywords that should only appear in the "eligibility" section vs the
# "revocation" section. Check your actual doc text and tighten these if
# they're too broad/narrow.
ELIGIBILITY_MARKERS = ["eligib", "qualify", "criteria", "may work remotely", "approved to work remotely"]
REVOCATION_MARKERS = ["revoke", "revocation", "terminated", "rescind", "withdrawn", "30 days notice"]

candidates = [
    "Can I work remotely from another country, and what happens if my remote arrangement gets revoked?",
    "What are the eligibility requirements for remote work?",
    "Under what circumstances can remote work be revoked?",
    "remote work eligibility and revocation policy",
    "Am I eligible to work remotely, and can that be taken away?",
    "What happens if my remote work arrangement is revoked?",
    "Who qualifies for remote work?",
]


def classify_coverage(text: str) -> str:
    text_lower = text.lower()
    has_elig = any(m in text_lower for m in ELIGIBILITY_MARKERS)
    has_revoke = any(m in text_lower for m in REVOCATION_MARKERS)
    if has_elig and has_revoke:
        return "BOTH (bad -- not missing context)"
    elif has_elig:
        return "eligibility only (good -- revocation missing)"
    elif has_revoke:
        return "revocation only (good -- eligibility missing)"
    else:
        return "NEITHER (bad -- wrong section entirely)"


def main():
    index = _get_index()
    retriever = index.as_retriever(similarity_top_k=1)

    for q in candidates:
        nodes = retriever.retrieve(q)
        chunk = nodes[0]
        coverage = classify_coverage(chunk.node.text)
        print(f"score={chunk.score:.3f} | {coverage:38s} | {q!r}")


if __name__ == "__main__":
    main()
