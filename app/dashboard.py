"""
Day 2, hour 6.5-8.

Streamlit dashboard: trace table with bucket badges, click into a trace to
see retrieved chunks / tool calls / final answer, RAGAS metrics, and the
suggested fix. This is the demoable artifact for the FDE interview script.

Run with: streamlit run app/dashboard.py

Uses classify_all() (disk-cached), NOT classify() directly — restarting
this app should never silently re-call Groq for traces already judged.
"""
import sys
from pathlib import Path

# streamlit run app/dashboard.py sets the import path relative to app/, not
# the project root, so `import src...` fails without this.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd

from src.ragas_eval import load_traces, compute_ragas_metrics
from src.classifier import classify_all

st.set_page_config(page_title="RAG Failure-Bucketing Diagnostic", layout="wide")
st.title("RAG Failure-Bucketing Diagnostic Tool")
st.caption(
    "Classifies RAG pipeline failures as retrieval, generation, or "
    "orchestration before recommending a fix — failure-bucketing before fixing."
)

BUCKET_ICON = {
    "retrieval": "🔵",
    "generation": "🟠",
    "orchestration": "🟣",
    "none": "🟢",
}

EXPECTED_BUCKET = {
    "stale_document": "retrieval",
    "missing_context": "retrieval",
    "hallucination_empty_context": "generation",
    "format_violation": "generation",
    "wrong_tool_selected": "orchestration",
    "tool_call_loop": "orchestration",
}


@st.cache_data(show_spinner="Loading traces and RAGAS metrics...")
def load_data():
    traces = load_traces()
    metrics = compute_ragas_metrics(traces)
    return traces, metrics


@st.cache_data(show_spinner="Classifying traces...")
def get_classifications(_traces, metrics_by_id):
    # classify_all() has its own disk cache (data/classifications_cache.json)
    # in addition to this in-memory Streamlit cache — belt and suspenders
    # against re-calling Groq on every rerun.
    return classify_all(_traces, metrics_by_id)


traces, metrics_by_id = load_data()

if not traces:
    st.info("No traces found in data/traces/. Run `python -m src.run_batch` first.")
    st.stop()

classifications = get_classifications(traces, metrics_by_id)

# --- Summary table + accuracy scorecard ---
rows = []
correct = 0
labeled_total = 0
for t in traces:
    c = classifications[t.trace_id]
    expected = EXPECTED_BUCKET.get(t.injected_failure) if t.injected_failure else None
    if expected:
        labeled_total += 1
        if c.bucket == expected:
            correct += 1
    rows.append({
        "trace_id": t.trace_id,
        "query": t.query,
        "injected_failure": t.injected_failure or "clean",
        "predicted_bucket": c.bucket,
        "confidence": round(c.confidence, 2),
        "source": c.source,
    })
df = pd.DataFrame(rows)

col1, col2, col3 = st.columns(3)
col1.metric("Total traces", len(traces))
col2.metric("Labeled scenarios", labeled_total)
if labeled_total:
    col3.metric("Accuracy on labeled traces", f"{correct}/{labeled_total}")

st.divider()

col_table, col_chart = st.columns([2, 1])
with col_table:
    st.subheader("Traces")
    st.dataframe(df, use_container_width=True, hide_index=True)
with col_chart:
    st.subheader("Bucket distribution")
    st.bar_chart(df["predicted_bucket"].value_counts())

st.divider()

# --- Trace detail view ---
selected_id = st.selectbox("Inspect a trace", df["trace_id"].tolist())
trace = next(t for t in traces if t.trace_id == selected_id)
classification = classifications[selected_id]

col_detail, col_result = st.columns(2)

with col_detail:
    st.subheader("Trace detail")
    st.markdown(f"**Query:** {trace.query}")
    st.markdown(f"**Final answer:** {trace.final_answer}")

    if trace.tool_calls:
        st.markdown("**Tool calls:**")
        for tc in trace.tool_calls:
            st.code(f"{tc.tool_name}({tc.input}) -> {tc.output[:200]}")

    if trace.retrieved_chunks:
        st.markdown("**Retrieved chunks:**")
        for c in trace.retrieved_chunks:
            label = f"{c.chunk_id[:8]} (score={c.score:.2f}, date={c.doc_date})"
            with st.expander(label):
                st.write(c.text)

with col_result:
    st.subheader("Classification")
    icon = BUCKET_ICON.get(classification.bucket, "")
    st.markdown(f"### {icon} {classification.bucket.upper()}")
    st.progress(classification.confidence, text=f"Confidence: {classification.confidence:.0%}")
    st.caption(f"Source: {classification.source}")

    if trace.injected_failure:
        expected = EXPECTED_BUCKET.get(trace.injected_failure)
        if classification.bucket == expected:
            st.success(f"Correct — expected {expected} for {trace.injected_failure}")
        else:
            st.error(f"Mismatch — expected {expected} for {trace.injected_failure}")

    st.markdown(f"**Reasoning:** {classification.reasoning}")
    st.markdown(f"**Suggested fix:** {classification.suggested_fix}")

    trace_metrics = metrics_by_id.get(selected_id)
    if trace_metrics:
        st.markdown("**RAGAS metrics:**")
        metrics_df = pd.DataFrame(
            {"score": trace_metrics.values()}, index=trace_metrics.keys()
        )
        st.bar_chart(metrics_df)
    else:
        st.caption("No RAGAS metrics for this trace (no retrieved context).")
