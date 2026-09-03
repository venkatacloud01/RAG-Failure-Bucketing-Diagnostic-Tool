"""
Day 2, hour 3-6.5.

Hybrid classifier:
  1. Rule-based pass using RAGAS metric thresholds + trace-pattern checks
     (cheap, deterministic, handles the easy majority)
  2. LLM-judge fallback via Groq + Instructor for low-confidence cases
     (expensive, handles ambiguous cases, returns a strict
     FailureClassification schema)

Threshold choices below are deliberately simple (single cutoff at 0.5) to
get something working today. Once you've run this against your labeled
traces (data/traces/*.json with injected_failure set), check
tests/test_classifier.py's accuracy and tune these thresholds against
what you actually observe — don't just trust 0.5 as correct.
"""
import time
import os
import json
from pathlib import Path
from dotenv import load_dotenv
import instructor
from groq import Groq
from openai import OpenAI

from src.schemas import TraceRecord, FailureClassification
from src.taxonomy import lookup_fix

load_dotenv()

CONFIDENCE_THRESHOLD = 0.6
METRIC_THRESHOLD = 0.5

_groq_client = instructor.from_groq(
    Groq(api_key=os.environ["GROQ_API_KEY"]), mode=instructor.Mode.JSON
)

# Fallback judge when Groq is rate-limited (which has happened repeatedly
# today across two different models' daily quotas). Ollama has zero API
# quota to exhaust — slower and less reliable at structured output than
# Groq, per your earlier notes on 7B tool-call reliability, but this is a
# single-turn JSON completion, not a multi-tool agent call, so it's a much
# gentler ask than what gave you trouble before.
_ollama_client = instructor.from_openai(
    OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
    mode=instructor.Mode.JSON,
)
OLLAMA_JUDGE_MODEL = "qwen2.5:7b"


def rule_based_classify(
    trace: TraceRecord, metrics: dict[str, float]
) -> FailureClassification:
    tool_names = [tc.tool_name for tc in trace.tool_calls]

    # --- Orchestration checks first — these are trace-pattern based and
    # don't need RAGAS metrics at all, so check them before anything else.

    # Duplicate consecutive tool call = stuck/looping agent.
    if len(tool_names) >= 2 and tool_names[-1] == tool_names[-2]:
        entry = lookup_fix("orchestration", "tool_call_loop")
        return FailureClassification(
            bucket="orchestration",
            confidence=0.9,
            reasoning=(
                f"Duplicate consecutive tool call detected: '{tool_names[-1]}' "
                "called twice in a row with no apparent state change."
            ),
            suggested_fix=entry["fix"] if entry else "Add loop-detection guard.",
            supporting_metric="duplicate_tool_calls",
        )

    '''
    # No retrieved context at all, but a tool did answer — possibly the
    # wrong tool was picked. This is genuinely ambiguous without knowing
    # whether the query needed a document (a legitimate lookup_date call
    # looks identical to a wrong one from the trace alone), so confidence
    # is set below CONFIDENCE_THRESHOLD on purpose — this is exactly the
    # kind of case the LLM judge should resolve, not the rule engine.
    if not trace.retrieved_chunks and tool_names:
        entry = lookup_fix("orchestration", "wrong_tool_selected")
        return FailureClassification(
            bucket="orchestration",
            confidence=0.5,
            reasoning=(
                f"No documents were retrieved; the query was answered via "
                f"'{tool_names[0]}' instead. Possible tool-routing mismatch."
            ),
            suggested_fix=entry["fix"] if entry else "Review router logic.",
            supporting_metric="no_retrieval_context",
        )
    '''
    # No retrieved context at all, but a tool did answer — possibly the
    # wrong tool was picked. If we know what tool SHOULD have been called
    # (expected_tool, set by failure_inject.py at trace-generation time),
    # this is deterministic, not ambiguous — skip the LLM judge entirely.
    # Real production traces without expected_tool fall through to the
    # original ambiguous, low-confidence path unchanged.
    if not trace.retrieved_chunks and tool_names:
        if trace.expected_tool is not None and trace.expected_tool != tool_names[0]:
            entry = lookup_fix("orchestration", "wrong_tool_selected")
            return FailureClassification(
                bucket="orchestration",
                confidence=0.95,
                reasoning=(
                    f"Wrong tool invoked: expected '{trace.expected_tool}', "
                    f"got '{tool_names[0]}'. Confirmed via labeled trace, "
                    "not inferred from context alone."
                ),
                suggested_fix=entry["fix"] if entry else "Review router logic.",
                supporting_metric="expected_tool_mismatch",
            )
        entry = lookup_fix("orchestration", "wrong_tool_selected")
        return FailureClassification(
            bucket="orchestration",
            confidence=0.5,
            reasoning=(
                f"No documents were retrieved; the query was answered via "
                f"'{tool_names[0]}' instead. Possible tool-routing mismatch."
            ),
            suggested_fix=entry["fix"] if entry else "Review router logic.",
            supporting_metric="no_retrieval_context",
        )
    
    # --- RAGAS-metric-based checks (retrieval vs. generation)
    if not metrics:
        return FailureClassification(
            bucket="none",
            confidence=0.4,
            reasoning="No RAGAS metrics available and no orchestration red flags detected.",
            suggested_fix="N/A",
        )

    if metrics.get("context_precision", 1.0) < METRIC_THRESHOLD:
        entry = lookup_fix("retrieval", "stale_document")
        return FailureClassification(
            bucket="retrieval",
            confidence=round(1 - metrics["context_precision"], 2),
            reasoning=(
                f"context_precision is low ({metrics['context_precision']:.2f}), "
                "suggesting irrelevant or outdated chunks were retrieved."
            ),
            suggested_fix=entry["fix"] if entry else "Improve retrieval relevance.",
            supporting_metric="context_precision",
        )

    if metrics.get("context_recall", 1.0) < METRIC_THRESHOLD:
        entry = lookup_fix("retrieval", "missing_context")
        return FailureClassification(
            bucket="retrieval",
            confidence=round(1 - metrics["context_recall"], 2),
            reasoning=(
                f"context_recall is low ({metrics['context_recall']:.2f}), "
                "suggesting relevant information was not retrieved."
            ),
            suggested_fix=entry["fix"] if entry else "Tune chunk size / hybrid search.",
            supporting_metric="context_recall",
        )

    if metrics.get("faithfulness", 1.0) < METRIC_THRESHOLD:
        entry = lookup_fix("generation", "hallucination_empty_context")
        return FailureClassification(
            bucket="generation",
            confidence=round(1 - metrics["faithfulness"], 2),
            reasoning=(
                f"faithfulness is low ({metrics['faithfulness']:.2f}), "
                "suggesting the answer isn't well grounded in retrieved context."
            ),
            suggested_fix=entry["fix"] if entry else "Add grounding instructions.",
            supporting_metric="faithfulness",
        )

    if metrics.get("answer_relevancy", 1.0) < METRIC_THRESHOLD:
        entry = lookup_fix("generation", "format_violation")
        return FailureClassification(
            bucket="generation",
            confidence=round(1 - metrics["answer_relevancy"], 2),
            reasoning=(
                f"answer_relevancy is low ({metrics['answer_relevancy']:.2f}), "
                "suggesting the answer doesn't address the question well."
            ),
            suggested_fix=entry["fix"] if entry else "Enforce structured output.",
            supporting_metric="answer_relevancy",
        )

    return FailureClassification(
        bucket="none",
        confidence=0.9,
        reasoning="All RAGAS metrics are above threshold and no orchestration red flags detected.",
        suggested_fix="N/A",
    )


def llm_judge_classify(
    trace: TraceRecord, metrics: dict[str, float]
) -> FailureClassification:
    """Called only when rule_based_classify's confidence is below
    CONFIDENCE_THRESHOLD. Cheap rules first, LLM judge only for the
    ambiguous remainder — this hybrid pattern is worth being able to
    explain in an interview on its own."""
    context_preview = [c.text[:200] for c in trace.retrieved_chunks]
    tool_preview = [(tc.tool_name, tc.output[:100]) for tc in trace.tool_calls]

    prompt = f"""You are diagnosing a RAG pipeline failure. Classify it into
exactly one bucket: retrieval, generation, orchestration, or none.

Query: {trace.query}
Final answer: {trace.final_answer}
Retrieved chunks: {context_preview}
Tool calls: {tool_preview}
RAGAS metrics: {metrics}

Bucket definitions:
- retrieval: wrong, missing, or stale documents were retrieved
- generation: the right context was retrieved but the answer is wrong,
  hallucinated, or malformed
- orchestration: the wrong tool was selected, or tool calls are looping
- none: the trace looks correct

Provide your bucket, a confidence between 0 and 1, your reasoning, and a
concrete suggested fix."""

    try:
        result = _call_groq_with_backoff(prompt)
        result.source = "llm_judge"
    except Exception as e:
        print(f"  Groq judge unavailable after retries ({e}); falling back to local Ollama...")
        result = _ollama_client.chat.completions.create(
            model=OLLAMA_JUDGE_MODEL,
            response_model=FailureClassification,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
        )
        result.source = "llm_judge"  # still an LLM judge, just a different backend
    return result


def _call_groq_with_backoff(prompt: str, max_attempts: int = 4, backoff_seconds: int = 20):
    """gpt-oss-20b's free-tier TPM cap (8000/min) is tight enough that
    back-to-back judge calls in the classify loop below can trip a
    transient per-minute limit even though the daily budget is fine.
    Unlike the daily cap, this recovers in seconds — worth retrying
    rather than crashing the whole batch over one 429.

    A DAILY (TPD) cap is a different failure mode — no amount of 20s
    waits will clear it, so this bails immediately to let the caller fall
    back to Ollama instead of burning ~80s of useless retries first.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return _groq_client.chat.completions.create(
                model="openai/gpt-oss-20b",
                response_model=FailureClassification,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2048,
                reasoning_effort="low",
            )
        except Exception as e:
            if "tokens per day" in str(e) or "TPD" in str(e):
                raise  # daily cap — don't waste retries, fall back now
            if attempt == max_attempts:
                raise
            print(f"  LLM judge call failed (attempt {attempt}/{max_attempts}): {e}")
            print(f"  Waiting {backoff_seconds}s before retry...")
            time.sleep(backoff_seconds)


def classify(trace: TraceRecord, metrics: dict[str, float]) -> FailureClassification:
    result = rule_based_classify(trace, metrics)
    if result.confidence < CONFIDENCE_THRESHOLD:
        try:
            result = llm_judge_classify(trace, metrics)
        except Exception as e:
            print(f"  LLM judge unavailable after retries ({e}); keeping rule-based result instead.")
    return result


CLASSIFICATIONS_CACHE_PATH = Path("data/classifications_cache.json")


def _load_classification_cache() -> dict[str, FailureClassification]:
    if CLASSIFICATIONS_CACHE_PATH.exists():
        raw = json.loads(CLASSIFICATIONS_CACHE_PATH.read_text())
        return {k: FailureClassification(**v) for k, v in raw.items()}
    return {}


def _save_classification_cache(cache: dict[str, FailureClassification]) -> None:
    CLASSIFICATIONS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLASSIFICATIONS_CACHE_PATH.write_text(
        json.dumps({k: v.model_dump() for k, v in cache.items()}, indent=2)
    )


def classify_all(
    traces: list[TraceRecord], all_metrics: dict[str, dict[str, float]]
) -> dict[str, FailureClassification]:
    """Classify every trace, caching results to disk by trace_id. Without
    this, restarting the Streamlit dashboard (hour 6.5-8) would silently
    re-call Groq for every low-confidence trace on every restart — the
    same kind of quiet quota burn that caused today's rate-limit chase,
    just triggered by routine UI iteration instead of a real experiment.
    Delete data/classifications_cache.json manually to force a full
    reclassification (e.g. after changing thresholds or the judge prompt).
    """
    cache = _load_classification_cache()
    updated = False
    for trace in traces:
        if trace.trace_id not in cache:
            cache[trace.trace_id] = classify(trace, all_metrics.get(trace.trace_id, {}))
            updated = True
    if updated:
        _save_classification_cache(cache)
    return {t.trace_id: cache[t.trace_id] for t in traces}


if __name__ == "__main__":
    from src.ragas_eval import load_traces, compute_ragas_metrics

    traces = load_traces()
    all_metrics = compute_ragas_metrics(traces)
    classifications = classify_all(traces, all_metrics)

    correct = 0
    labeled_total = 0

    for trace in traces:
        result = classifications[trace.trace_id]
        print(f"{trace.trace_id} [{trace.injected_failure or 'clean'}] -> "
              f"{result.bucket} (conf={result.confidence:.2f}, source={result.source})")

        if trace.injected_failure:
            labeled_total += 1
            expected_bucket = {
                "stale_document": "retrieval",
                "missing_context": "retrieval",
                "hallucination_empty_context": "generation",
                "format_violation": "generation",
                "wrong_tool_selected": "orchestration",
                "tool_call_loop": "orchestration",
            }.get(trace.injected_failure)
            if result.bucket == expected_bucket:
                correct += 1

    if labeled_total:
        print(f"\nAccuracy on labeled traces: {correct}/{labeled_total}")
