"""
Complaint -> architecture -> eval lookup table.

TODO: port your existing FDE reference doc taxonomy in here. This is what
lets the classifier hand back a concrete, defensible fix instead of just a
bucket label. Seeded with the 6 scenarios from the build plan below —
extend freely as you add more failure_inject.py scenarios.
"""

# Each entry: bucket -> scenario_key -> {signal, fix}
TAXONOMY: dict[str, dict[str, dict[str, str]]] = {
    "retrieval": {
        "stale_document": {
            "signal": "Low context_precision; correct-topic-wrong-date chunk retrieved",
            "fix": "Add recency metadata to chunks and re-rank retrieval results by date",
        },
        "missing_context": {
            "signal": "Low context_recall",
            "fix": "Tune chunk size / overlap, or add hybrid (keyword + vector) search",
        },
    },
    "generation": {
        "hallucination_empty_context": {
            "signal": "Low faithfulness with empty/irrelevant retrieved context",
            "fix": "Add explicit grounding instruction + refuse-on-empty-context guard",
        },
        "format_violation": {
            "signal": "Low answer_relevancy; output fails schema validation",
            "fix": "Enforce structured output via function-calling or Instructor",
        },
    },
    "orchestration": {
        "wrong_tool_selected": {
            "signal": "Retrieval/generation metrics look fine; trace shows mismatched tool_call",
            "fix": "Improve router prompt; add few-shot examples for tool selection",
        },
        "tool_call_loop": {
            "signal": "Trace shows duplicate consecutive tool_calls with no state change",
            "fix": "Add loop-detection guard and a max-step budget to the agent graph",
        },
    },
}


def lookup_fix(bucket: str, scenario_key: str) -> dict | None:
    """Look up the reference signal + fix for a given bucket/scenario.
    Used by the classifier to attach `suggested_fix` to a FailureClassification.
    """
    return TAXONOMY.get(bucket, {}).get(scenario_key)
