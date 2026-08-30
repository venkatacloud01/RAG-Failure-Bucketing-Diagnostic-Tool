"""
Day 2, hour 0-2.

Compute RAGAS metrics per trace: context_precision, context_recall,
faithfulness, answer_relevancy. These are the evidentiary numbers the
rule-based classifier thresholds against in classifier.py.

RAGAS defaults to OpenAI for its LLM judge and embeddings unless told
otherwise — wired here to Groq (judge) and your local bge model
(embeddings) instead, matching the original plan's "Groq for judge +
scale" role.

CAVEAT worth understanding, not just running: context_recall needs a real
reference answer (ground_truth) to compare retrieved context against. Your
traces don't have hand-written ground truth, so this falls back to using
final_answer as its own ground_truth — which makes context_recall
trivially high (it's comparing an answer to itself) rather than
meaningful. Fine for getting the pipeline working today; if you have time,
hand-write 5-10 real ground_truth answers for your CLEAN_QUERIES and this
metric becomes actually diagnostic.
"""
import json
import os
import sys
import types
from pathlib import Path

from dotenv import load_dotenv

# ragas unconditionally imports ChatVertexAI from a langchain_community path
# that was removed in current langchain_community releases — this breaks
# `import ragas` entirely for anyone not using Google VertexAI, including
# us (we're using Groq). Rather than fight pip dependency resolution across
# ragas/langchain-community/langchain-core versions, satisfy the import
# directly: ragas never actually calls this class unless you select
# VertexAI as your LLM, so a dummy stand-in is enough.
# Upstream bug: https://github.com/explodinggradients/ragas/issues/2745
if "langchain_community.chat_models.vertexai" not in sys.modules:
    _fake_vertexai_module = types.ModuleType("langchain_community.chat_models.vertexai")

    class ChatVertexAI:  # dummy — never instantiated since we use Groq, not VertexAI
        pass

    _fake_vertexai_module.ChatVertexAI = ChatVertexAI
    sys.modules["langchain_community.chat_models.vertexai"] = _fake_vertexai_module

from datasets import Dataset
from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.metrics import context_precision, context_recall, faithfulness, answer_relevancy

# answer_relevancy generates multiple candidate questions per answer as a
# single n>1 completion request (strictness controls how many). Groq's API
# rejects any n other than 1, so this must be lowered here regardless of
# what ragas's default is.
answer_relevancy.strictness = 1

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from src.schemas import TraceRecord

load_dotenv()

RAGAS_LLM = LangchainLLMWrapper(
    ChatGroq(
        model="openai/gpt-oss-20b",
        api_key=os.environ["GROQ_API_KEY"],
        max_tokens=4096,
        # gpt-oss-20b is a reasoning model — it burns tokens on hidden
        # chain-of-thought before the actual answer, which was causing
        # LLMDidNotFinishException (ran out of max_tokens mid-reasoning)
        # and slow generations that exceeded the RunConfig timeout below.
        # "low" trades some reasoning depth for speed/token budget, which
        # is the right trade for a classification task like this.
        reasoning_effort="low",
    )
)
RAGAS_EMBEDDINGS = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
)


def load_traces(trace_dir: str = "data/traces") -> list[TraceRecord]:
    traces = []
    for path in Path(trace_dir).glob("*.json"):
        traces.append(TraceRecord.model_validate_json(path.read_text()))
    return traces


def _trace_to_ragas_row(trace: TraceRecord) -> dict:
    contexts = [c.text for c in trace.retrieved_chunks] or ["(no context retrieved)"]
    return {
        "question": trace.query,
        "answer": trace.final_answer,
        "contexts": contexts,
        "ground_truth": trace.ground_truth or trace.final_answer,
    }


METRICS_CACHE_PATH = Path("data/ragas_metrics_cache.json")


def _load_cache() -> dict[str, dict[str, float]]:
    if METRICS_CACHE_PATH.exists():
        return json.loads(METRICS_CACHE_PATH.read_text())
    return {}


def _save_cache(cache: dict[str, dict[str, float]]) -> None:
    METRICS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_CACHE_PATH.write_text(json.dumps(cache, indent=2))


def compute_ragas_metrics(traces: list[TraceRecord]) -> dict[str, dict[str, float]]:
    """Returns {trace_id: {metric_name: score}}. Traces with no
    retrieved_chunks (e.g. lookup_date-only answers, or the hand-built
    tool_call_loop repro) are skipped — RAGAS's retrieval metrics don't
    apply to them, and that's fine: those are orchestration-bucket
    candidates the classifier will catch via trace-pattern checks instead.

    Results are cached to disk by trace_id (data/ragas_metrics_cache.json).
    Every classifier.py run was recomputing all 48 traces from scratch —
    on a 200k-token/day free-tier cap, that burns your entire daily budget
    in 1-2 runs while you're iterating on thresholds. Only NEW trace_ids
    (e.g. after running run_batch.py again) actually hit the Groq API now.
    Delete the cache file manually if you want to force a full recompute.
    """
    cache = _load_cache()
    scoreable = [t for t in traces if t.retrieved_chunks]
    uncached = [t for t in scoreable if t.trace_id not in cache]

    if uncached:
        print(f"Scoring {len(uncached)} new traces via Groq ({len(scoreable) - len(uncached)} already cached)...")
        rows = [_trace_to_ragas_row(t) for t in uncached]
        dataset = Dataset.from_list(rows)

        result = evaluate(
            dataset,
            metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
            llm=RAGAS_LLM,
            embeddings=RAGAS_EMBEDDINGS,
            # Pulled back to sequential — concurrent requests were likely
            # queueing against gpt-oss-20b's reasoning latency and tipping
            # over the timeout even though the model itself would have
            # finished given enough time. Raised timeout accordingly.
            run_config=RunConfig(max_workers=1, timeout=90, max_retries=5, max_wait=30),
        )
        result_df = result.to_pandas()

        skipped_nan = 0
        for trace, (_, row) in zip(uncached, result_df.iterrows()):
            scores = {
                "context_precision": float(row["context_precision"]),
                "context_recall": float(row["context_recall"]),
                "faithfulness": float(row["faithfulness"]),
                "answer_relevancy": float(row["answer_relevancy"]),
            }
            # A failed job comes back as NaN, not an exception. Comparing
            # NaN < 0.5 in classifier.py silently evaluates to False —
            # meaning a genuinely failed score would look "fine" to the
            # rule-based classifier instead of missing. Skip caching these
            # entirely so they get retried on the next run rather than
            # permanently poisoning the cache with a false-clean reading.
            if any(v != v for v in scores.values()):  # v != v is the NaN check
                skipped_nan += 1
                continue
            cache[trace.trace_id] = scores

        if skipped_nan:
            print(f"  {skipped_nan} trace(s) had failed (NaN) metrics — not cached, will retry next run.")
        _save_cache(cache)
    else:
        print(f"All {len(scoreable)} scoreable traces already cached — no Groq calls made.")

    return {t.trace_id: cache[t.trace_id] for t in scoreable if t.trace_id in cache}


if __name__ == "__main__":
    traces = load_traces()
    print(f"Loaded {len(traces)} traces, scoring {sum(1 for t in traces if t.retrieved_chunks)} of them...")
    metrics = compute_ragas_metrics(traces)
    print(json.dumps(metrics, indent=2))
