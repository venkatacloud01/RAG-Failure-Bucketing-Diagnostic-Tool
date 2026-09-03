"""
Threshold tuning for the retrieval-failure bucket.

Problem: stale_document / missing_context traces are landing in "none"
because RAGAS thresholds (context_precision, context_recall) tuned for a
healthy pipeline don't get breached by degraded-but-not-catastrophic
retrieval.

Approach: pull your cached RAGAS scores for the labeled traces, split by
ground-truth label, and find the threshold that actually separates
"stale_document"/"missing_context" from "none" -- instead of trusting a
default cutoff (e.g. 0.5 or 0.7).

Assumes your existing disk cache for RAGAS scores. Adjust CACHE_PATH and
the label field name to match your actual schema.
"""

import json
from pathlib import Path
from dataclasses import dataclass
import numpy as np

CACHE_PATH = Path("./data/ragas_metrics_cache.json")
TRACES_DIR = Path("./data/traces")  # filenames encode ground truth: {trace_id}_{label}.json
METRICS_TO_CHECK = ["context_precision", "context_recall", "faithfulness"]
RETRIEVAL_FAILURE_LABELS = {"stale_document", "missing_context"}
FAILURE_SUFFIXES = {"missing_context", "stale_document", "wrong_tool_selected"}  # extend as your taxonomy grows


@dataclass
class TraceScore:
    trace_id: str
    label: str  # ground-truth bucket, derived from filename: stale_document / missing_context / wrong_tool_selected / none
    scores: dict  # {metric_name: float}


def parse_label_from_filename(filename: str) -> tuple[str, str]:
    """
    'cd0b233b_missing_context.json' -> ('cd0b233b', 'missing_context')
    '48836902.json'                 -> ('48836902', 'none')   # no injected failure
    """
    stem = filename.removesuffix(".json")
    parts = stem.split("_", 1)
    trace_id = parts[0]
    label = parts[1] if len(parts) > 1 else "none"
    return trace_id, label


def load_labeled_scores(cache_path: Path, traces_dir: Path) -> list[TraceScore]:
    """
    Join RAGAS scores (keyed by trace_id in cache_path) with ground-truth
    labels (encoded in data/traces/ filenames).
    """
    ragas_cache = json.loads(cache_path.read_text())  # {trace_id: {metric: score}}

    out = []
    missing_from_cache = []
    for trace_file in traces_dir.glob("*.json"):
        trace_id, label = parse_label_from_filename(trace_file.name)
        if trace_id not in ragas_cache:
            missing_from_cache.append(trace_id)
            continue
        scores = {m: ragas_cache[trace_id].get(m) for m in METRICS_TO_CHECK}
        out.append(TraceScore(trace_id=trace_id, label=label, scores=scores))

    if missing_from_cache:
        print(f"Warning: {len(missing_from_cache)} trace file(s) have no matching RAGAS cache entry: {missing_from_cache}")

    return out


def find_best_threshold(scores: list[TraceScore], metric: str) -> dict:
    """
    For a given metric, find the threshold that best separates
    retrieval-failure traces (should score LOW) from healthy traces
    (should score HIGH, i.e. correctly bucketed as "none").

    Uses a simple max-margin sweep over observed score values rather than
    an ROC/AUC library, so you can see exactly what's happening with a
    small labeled set (which is almost certainly what you have).
    """
    retrieval_fail = [s.scores[metric] for s in scores if s.label in RETRIEVAL_FAILURE_LABELS and s.scores[metric] is not None]
    healthy = [s.scores[metric] for s in scores if s.label == "none" and s.scores[metric] is not None]

    if not retrieval_fail or not healthy:
        return {"metric": metric, "error": "insufficient labeled examples in one or both classes"}

    candidates = sorted(set(retrieval_fail + healthy))
    best = {"threshold": None, "accuracy": -1, "fail_below": None, "healthy_above": None}

    for t in candidates:
        # Hypothesis: retrieval failures score BELOW threshold, healthy ABOVE
        fail_correct = sum(1 for v in retrieval_fail if v < t)
        healthy_correct = sum(1 for v in healthy if v >= t)
        acc = (fail_correct + healthy_correct) / (len(retrieval_fail) + len(healthy))
        if acc > best["accuracy"]:
            best = {
                "threshold": t,
                "accuracy": acc,
                "fail_below": fail_correct,
                "fail_total": len(retrieval_fail),
                "healthy_above": healthy_correct,
                "healthy_total": len(healthy),
            }

    return {
        "metric": metric,
        "n_retrieval_fail": len(retrieval_fail),
        "n_healthy": len(healthy),
        "retrieval_fail_stats": {"mean": float(np.mean(retrieval_fail)), "std": float(np.std(retrieval_fail))},
        "healthy_stats": {"mean": float(np.mean(healthy)), "std": float(np.std(healthy))},
        "best_threshold": best,
    }


def main():
    if not CACHE_PATH.exists():
        print(f"No cache found at {CACHE_PATH} -- point CACHE_PATH at your actual RAGAS score cache.")
        return
    if not TRACES_DIR.exists():
        print(f"No traces dir found at {TRACES_DIR} -- point TRACES_DIR at your labeled trace files.")
        return

    scores = load_labeled_scores(CACHE_PATH, TRACES_DIR)
    print(f"Loaded {len(scores)} labeled traces\n")

    for metric in METRICS_TO_CHECK:
        result = find_best_threshold(scores, metric)
        print(f"--- {metric} ---")
        if "error" in result:
            print(f"  {result['error']}")
            continue
        print(f"  retrieval-fail: mean={result['retrieval_fail_stats']['mean']:.3f} std={result['retrieval_fail_stats']['std']:.3f} (n={result['n_retrieval_fail']})")
        print(f"  healthy:        mean={result['healthy_stats']['mean']:.3f} std={result['healthy_stats']['std']:.3f} (n={result['n_healthy']})")
        b = result["best_threshold"]
        print(f"  best threshold: {b['threshold']:.3f} -> {b['accuracy']*100:.1f}% separation accuracy")
        print(f"    fail correctly below:    {b['fail_below']}/{b['fail_total']}")
        print(f"    healthy correctly above: {b['healthy_above']}/{b['healthy_total']}")
        print()

    print("If separation accuracy is still poor (<80%) for all metrics, the signal")
    print("probably isn't in single-metric thresholds at all -- consider a combined")
    print("score (e.g. weighted sum or a small logistic model over context_precision")
    print("+ context_recall) rather than tuning one metric in isolation.")


if __name__ == "__main__":
    main()
