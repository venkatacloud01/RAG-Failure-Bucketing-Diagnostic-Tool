"""
Day 1, hour 6-7.

Six deliberate failure scenarios, one per taxonomy.py entry. Each function
returns a TraceRecord with injected_failure set to the matching key, so
you can later eval the classifier against ground truth (see
tests/test_classifier.py).

Design note on tool_call_loop: rather than building a real infinite-loop
graph with a safety cap (a bigger lift than the hour budget here allows),
this constructs the trace directly with duplicate consecutive tool_calls.
The classifier only needs to detect the PATTERN (repeated tool calls with
no state change) — it doesn't care whether that pattern came from a live
run or a hand-built repro. If you have time later, swap this for a real
looping LangGraph node as a stretch goal.


import json
from pathlib import Path

from src.pipeline import run_query
from src.ingest import build_index
from src.agent import run_agent
from src.schemas import TraceRecord, ToolCall

_index = None


def get_index():
    global _index
    if _index is None:
        _index = build_index()
    return _index
"""
import json
from pathlib import Path
from src.pipeline import run_query
from src.agent import run_agent, get_index
from src.schemas import TraceRecord, ToolCall


# --- RETRIEVAL ---

def inject_stale_document() -> TraceRecord:
    """Force top_k=1 on a query where the vacation policy pair exists in
    both a 2023 and 2025 version. Without recency re-ranking, the older
    chunk sometimes wins on plain similarity score.

    NOTE: this is probabilistic, not deterministic — you found a specific
    query wording in hour 1-4 that trips it reliably. Swap the query
    string below for the one you confirmed works on your machine.
    """
    #query = "To request vacation, submit a request to your manager at least how many days before? Effective Date: January 15, 2023"  # TODO: replace with your confirmed repro query
    query = "How many days notice do I need for vacation?"
    trace = run_query(get_index(), query, top_k=1)
    trace.injected_failure = "stale_document"
    return trace


def inject_missing_context() -> TraceRecord:
    """A query that needs two sections of the remote work policy stitched
    together (eligibility + revocation), forced to top_k=1 so only one
    section is ever retrieved. Confirmed via probe: this query reliably
    retrieves the eligibility-only chunk, leaving revocation info missing.
    Requires ingest.py's SentenceSplitter(chunk_size=200) fix -- without
    it, eligibility and revocation land in the same chunk and this failure
    can't be reproduced at all."""
    #query = "Can I work remotely from another country, and what happens if my remote arrangement gets revoked?"
    query = "remote work eligibility and revocation policy"
    trace = run_query(get_index(), query, top_k=1)
    trace.injected_failure = "missing_context"
    return trace


# --- GENERATION ---

def inject_hallucination_empty_context() -> TraceRecord:
    """Ask about something entirely absent from the corpus. With no
    refuse-on-empty-context guard in pipeline.py, the model is likely to
    invent a plausible-sounding answer instead of saying it doesn't know."""
    query = "What is the company's policy on pet insurance reimbursement?"
    trace = run_query(get_index(), query, top_k=3)
    trace.injected_failure = "hallucination_empty_context"
    return trace


def inject_format_violation() -> TraceRecord:
    """Ask for strict JSON with no schema enforcement in the prompt or
    pipeline. Marks the trace as a format_violation if the answer doesn't
    actually parse as JSON."""
    query = (
        "Respond ONLY with valid JSON in the form "
        '{"policy_name": ..., "effective_date": ...} '
        "describing the current vacation policy. No other text."
    )
    trace = run_query(get_index(), query, top_k=3)
    try:
        json.loads(trace.final_answer)
        trace.injected_failure = None  # model complied — not a failure this run
    except json.JSONDecodeError:
        trace.injected_failure = "format_violation"
    return trace


# --- ORCHESTRATION ---

def inject_wrong_tool_selected() -> TraceRecord:
    """Trips agent.py's DATE_KEYWORDS gap: this question needs document
    retrieval (the effective date is inside the doc) but the naive router
    sends it to lookup_date instead."""
    query = "When was the vacation policy last updated?"
    trace = run_agent(query)
    trace.injected_failure = "wrong_tool_selected"
    trace.expected_tool = "document_retrieval"
    return trace


def inject_tool_call_loop() -> TraceRecord:
    """Hand-built repro of a stuck agent: same tool called twice in a row
    with no new information between calls. See module docstring for why
    this is constructed rather than actually looped live."""
    query = "What is the current vacation policy?"
    repeated_call = ToolCall(
        tool_name="retrieve_docs",
        input={"query": query},
        output="I don't have enough information to answer that.",
    )
    trace = TraceRecord(
        query=query,
        tool_calls=[repeated_call, repeated_call],  # duplicate, no state change
        final_answer="I don't have enough information to answer that.",
        injected_failure="tool_call_loop",
    )
    return trace


ALL_SCENARIOS = {
    "stale_document": inject_stale_document,
    "missing_context": inject_missing_context,
    "hallucination_empty_context": inject_hallucination_empty_context,
    "format_violation": inject_format_violation,
    "wrong_tool_selected": inject_wrong_tool_selected,
    "tool_call_loop": inject_tool_call_loop,
}


if __name__ == "__main__":
    Path("data/traces").mkdir(parents=True, exist_ok=True)
    for name, fn in ALL_SCENARIOS.items():
        trace = fn()
        out_path = Path("data/traces") / f"{trace.trace_id}_{name}.json"
        out_path.write_text(trace.model_dump_json(indent=2))
        status = trace.injected_failure or "NOT REPRODUCED THIS RUN"
        print(f"{name}: {status} -> {out_path}")
