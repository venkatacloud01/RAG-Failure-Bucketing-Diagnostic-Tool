# RAG Failure-Bucketing Diagnostic Tool

A diagnostic tool that classifies RAG pipeline failures as **retrieval**,
**generation**, or **orchestration** — and recommends a concrete fix for
each — before anyone reaches for a bigger model.

## Why this exists

When a RAG-backed product gives a wrong answer, the instinctive response
is usually "the model needs to be smarter." Most of the time that's wrong.
The failure is almost always traceable to one of three distinct layers:

- **Retrieval** — the wrong documents were fetched (stale, incomplete, or irrelevant)
- **Generation** — the right documents were fetched, but the answer misuses them
- **Orchestration** — the agent picked the wrong tool, or got stuck in a loop

Diagnosing which layer actually failed — before touching architecture —
is the discipline this tool operationalizes. It ingests query traces from
a small RAG agent, scores them with RAGAS, classifies each failure into
one of the three buckets using a hybrid rule-based + LLM-judge approach,
and surfaces everything in a Streamlit dashboard with a taxonomy-backed
suggested fix.

**Current accuracy on labeled failure scenarios:** see the dashboard
scorecard or `data/classifications_cache.json` for the live number.

## Architecture

```mermaid
flowchart LR
    Q[Query] --> A[LangGraph Agent]
    A -->|retrieve_docs| R[LlamaIndex + ChromaDB<br/>bge-small embeddings]
    A -->|lookup_date| T[Second tool<br/>creates routing ambiguity]
    R --> GEN[Generation<br/>local Ollama / Qwen2.5]
    T --> GEN
    GEN --> TR[TraceRecord logged<br/>to data/traces/]
    TR --> RAGAS[RAGAS metrics<br/>Groq gpt-oss-20b judge]
    TR --> RULE[Rule-based classifier<br/>metric thresholds +<br/>trace-pattern checks]
    RAGAS --> RULE
    RULE -->|confidence < 0.6| JUDGE[LLM judge<br/>Groq → Ollama fallback]
    RULE -->|confidence >= 0.6| OUT[FailureClassification<br/>+ suggested fix]
    JUDGE --> OUT
    OUT --> DASH[Streamlit Dashboard]
```

**How a query flows through the system:**

1. A query enters the **LangGraph agent** (`src/agent.py`), which routes it
   to one of two tools using a deliberately simple keyword-based router.
2. `retrieve_docs` calls the **LlamaIndex/ChromaDB pipeline**
   (`src/pipeline.py`, `src/ingest.py`) to fetch relevant chunks from the
   corpus and generate an answer via a local Ollama model. `lookup_date`
   is a second, unrelated tool that exists purely to make wrong-tool
   routing possible to reproduce.
3. Every query produces a structured **`TraceRecord`** (`src/schemas.py`)
   — the query, retrieved chunks, tool calls, and final answer — logged
   to `data/traces/`.
4. **RAGAS** (`src/ragas_eval.py`) scores each trace's retrieval and
   generation quality (`context_precision`, `context_recall`,
   `faithfulness`, `answer_relevancy`), using Groq as the judge model.
5. The **hybrid classifier** (`src/classifier.py`) tries cheap rule-based
   thresholds first. If confidence is low, it escalates to an **LLM
   judge** — Groq primary, local Ollama as fallback if Groq is
   rate-limited — which returns a structured `FailureClassification` via
   Instructor.
6. Every classification carries a **suggested fix** pulled from
   `src/taxonomy.py`, a lookup table mapping each failure scenario to a
   concrete architectural remedy.
7. The **Streamlit dashboard** (`app/dashboard.py`) presents all of this:
   a sortable trace table, a bucket-distribution chart, and a per-trace
   detail view with RAGAS metrics, reasoning, and the suggested fix.

## Project structure

```
rag-failure-diagnostic/
├── data/
│   ├── corpus/                    # Synthetic source documents (see below)
│   ├── traces/                    # Logged TraceRecord JSON files (git-ignored)
│   ├── ragas_metrics_cache.json   # Disk cache of RAGAS scores by trace_id (git-ignored)
│   └── classifications_cache.json # Disk cache of classifications by trace_id (git-ignored)
├── src/
│   ├── schemas.py           # Pydantic models: TraceRecord, FailureClassification
│   ├── taxonomy.py          # Failure scenario -> signal -> suggested fix lookup table
│   ├── ingest.py            # Builds the Chroma vector index from data/corpus/
│   ├── inspect_chroma.py    # Dev utility — peek at what got indexed
│   ├── pipeline.py          # Baseline LlamaIndex query engine (retrieval + generation)
│   ├── agent.py             # LangGraph agent: 2-tool router, deliberately imperfect
│   ├── failure_inject.py    # 6 labeled, reproducible failure scenarios
│   ├── run_batch.py         # Generates ~36 traces (clean + failure + variant queries)
│   ├── ragas_eval.py        # RAGAS scoring, with disk caching and Groq/VertexAI workarounds
│   └── classifier.py        # Hybrid rule-based + LLM-judge classifier, with 3-tier fallback
├── app/
│   └── dashboard.py         # Streamlit UI — trace table, charts, per-trace detail view
├── tests/
│   └── test_classifier.py   # Accuracy check against labeled failure scenarios
├── notebooks/
│   └── 01_explore.ipynb     # Scratchpad, not part of the shipped tool
├── requirements.txt
├── .env.example              # Template for GROQ_API_KEY — copy to .env, never commit .env
└── rag-failure-diagnostic-buildplan.md   # Original 2-day build plan this project followed
```

## What's in the corpus

`data/corpus/` contains 9 synthetic markdown "company policy" documents,
deliberately constructed to make specific failure modes reproducible:

- **Vacation policy** and **expense policy** each have an old and a
  current version (filenames carry the effective date), so retrieval can
  surface the stale one without a recency filter.
- **Remote work policy** is a long, multi-section document, so a query
  needing two sections stitched together can expose under-retrieval.
- Onboarding, IT security, and parental leave policies round out the
  corpus with topic diversity so retrieval has real distinctions to make.

## Failure taxonomy

| Bucket | Scenario | Signal | Suggested fix |
|---|---|---|---|
| Retrieval | `stale_document` | Low `context_precision`; wrong-date chunk retrieved | Add recency metadata + re-rank by date |
| Retrieval | `missing_context` | Low `context_recall` | Tune chunk size / hybrid search |
| Generation | `hallucination_empty_context` | Low `faithfulness` with empty/weak context | Add refuse-on-empty-context guard |
| Generation | `format_violation` | Answer fails schema validation | Enforce structured output (Instructor/function-calling) |
| Orchestration | `wrong_tool_selected` | No retrieved context; wrong tool answered | Improve router prompt / few-shot examples |
| Orchestration | `tool_call_loop` | Duplicate consecutive tool calls | Add loop-detection guard + max-step budget |

Full detail and fix text lives in `src/taxonomy.py`.

## Getting started

### Prerequisites

- Python 3.11
- [Ollama](https://ollama.com) installed and running locally
- A free [Groq](https://console.groq.com) API key

### Setup

```bash
git clone <your-repo-url>
cd rag-failure-diagnostic

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set GROQ_API_KEY=<your key>

ollama pull qwen2.5:7b
ollama serve   # if not already running in the background
```

### Build and run, in order

```bash
python -m src.ingest          # build the Chroma index from data/corpus/
python -m src.inspect_chroma  # optional — sanity-check what got indexed
python -m src.pipeline        # test baseline retrieval + generation on one query
python -m src.agent           # test the LangGraph router on a clean and an ambiguous query
python -m src.failure_inject  # generate the 6 labeled failure scenarios into data/traces/
python -m src.run_batch       # generate ~36 more traces (clean queries + phrasing variants)
python -m src.classifier      # score all traces with RAGAS, then classify them
streamlit run app/dashboard.py
```

Each step writes to `data/traces/` or a cache file, so later steps don't
require re-running earlier ones unless you change the corpus or the
pipeline logic.

## Configuration

All configuration lives in `.env` (copied from `.env.example`):

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Used for the RAGAS judge model and the classifier's primary LLM judge |

Model choices are set directly in code, not env vars, since they're
tightly coupled to how each component is used:

| Component | Model | Where |
|---|---|---|
| Pipeline generation | `qwen2.5:7b` via Ollama | `src/pipeline.py` |
| RAGAS judge | `openai/gpt-oss-20b` via Groq | `src/ragas_eval.py` |
| Classifier LLM judge (primary) | `openai/gpt-oss-20b` via Groq | `src/classifier.py` |
| Classifier LLM judge (fallback) | `qwen2.5:7b` via Ollama | `src/classifier.py` |

## Resilience design

Both the RAGAS judge and the classifier's LLM judge run against Groq's
free tier, which has real constraints: daily and per-minute token caps,
and models that get deprecated or renamed without much notice. Rather
than architect around a single provider, the classifier judge has a
three-tier fallback: **Groq → local Ollama → rule-based-only**. A daily
quota error is detected specifically and skips straight to Ollama instead
of wasting retry attempts on a wait that can't help. RAGAS metrics and
classification results are both cached to disk
(`data/ragas_metrics_cache.json`, `data/classifications_cache.json`) so
iterating on thresholds or the dashboard doesn't silently re-burn API
quota on traces that haven't changed.

## Known limitations

- **`context_recall` is not fully meaningful yet.** RAGAS needs a real
  reference answer (`ground_truth`) to score this metric properly; traces
  currently fall back to using `final_answer` as its own ground truth,
  which makes the score less diagnostic than it could be. Hand-writing
  real ground-truth answers for the clean queries would fix this.
- **Classifier accuracy on labeled scenarios is a work in progress.**
  Known gap at time of writing: RAGAS-metric thresholds don't reliably
  separate `stale_document`/`missing_context` traces from clean ones on
  this small synthetic corpus, and the LLM judge sometimes favors
  "retrieval" over "orchestration" for `wrong_tool_selected` cases where
  no context was retrieved. Both are threshold/prompt tuning problems,
  not architectural ones — see the dashboard for current per-scenario
  results.
- **`ragas<0.4` is pinned deliberately.** Version 0.4.x has a broken
  unconditional import of `ChatVertexAI` from a `langchain_community` path
  that no longer exists, which breaks `import ragas` for anyone not using
  Google VertexAI. `ragas_eval.py` also carries a defensive import shim
  for this in case a future `ragas` release reintroduces the problem.
- **Groq model IDs and free-tier quotas change quickly.** If
  `openai/gpt-oss-20b` starts erroring with a 404, run
  `curl https://api.groq.com/openai/v1/models -H "Authorization: Bearer $GROQ_API_KEY"`
  to check the current lineup rather than trusting search results — this
  project already migrated off two deprecated/renamed models during
  development.

## Diagnostic Journey

This project's threshold-tuning pipeline looked broken for a long time
before it was actually broken for a *single* reason. What follows is the
real sequence of bugs found underneath it — five separate issues, each
uncovered by refusing to trust a suspicious result and tracing it back to
source rather than tuning around it.

### 1. RAGAS scores were identical for healthy and failing traces

**Symptom:** Running threshold tuning against the labeled dataset produced
zero separation — `context_recall` and `faithfulness` scored `1.0` with
`std=0.0` for *both* the retrieval-failure class and the healthy class.
No threshold can separate two identical distributions.

**Investigation:** Rather than assume the RAGAS scoring was wrong, pulled
the raw content of a trace labeled `stale_document` and read it directly.

**Root cause:** The trace's retrieved chunk was the *current* 2025
vacation policy, not a stale one. `failure_inject.py`'s `inject_stale_document()`
was stamping `injected_failure = "stale_document"` on the trace without
actually causing retrieval to return stale content — the query it used
was a placeholder that had never been confirmed to reproduce the failure.
RAGAS was scoring the trace correctly; the trace itself was mislabeled.

**Fix:** Built a probe script (`probe_stale_query.py`) to test candidate
queries directly against the retriever and confirm which one reliably
pulled the 2023 (stale) document at `top_k=1`. Hardcoded the confirmed
query into the injector.

### 2. The missing_context injector was structurally incapable of failing

**Symptom:** Applying the same probe technique to `inject_missing_context`,
every single candidate query returned a chunk containing *both* the
eligibility and revocation content the failure was supposed to split apart.

**Investigation:** Inspected the actual chunk being retrieved instead of
continuing to try new query phrasings.

**Root cause:** No explicit chunk splitter was configured in `ingest.py`,
so documents used LlamaIndex's default `SentenceSplitter` (chunk_size=1024
*tokens*). The entire remote work policy — all six sections, 1,685
characters — fit inside a single chunk. No query could ever retrieve
"only eligibility" because eligibility and revocation were never separate
retrievable units in the first place.

**Fix:** Added an explicit `SentenceSplitter(chunk_size=200, chunk_overlap=20)`
to `ingest.py`, sized to split multi-section policy docs while leaving
short single-topic docs intact.

### 3. The vector index silently accumulated duplicate documents

**Symptom:** While verifying the chunk_size fix, a `top_k=10` retrieval
returned 10 results with *identical* text and *identical* similarity
score to three decimal places — a strong signal of duplication, not
coincidence.

**Investigation:** Checked the source corpus on disk (one copy of each
document, confirmed via `grep -c`) versus the ingestion code.

**Root cause:** `build_index()` called `chroma_client.get_or_create_collection()`
without ever clearing prior contents. Every re-run of ingestion during
development re-embedded and re-inserted the same documents on top of
whatever was already in the persistent Chroma store — silently, with no
error, no warning, and no dedup check.

**Fix:** `build_index()` now explicitly deletes the collection before
recreating it on every call, guaranteeing a clean rebuild rather than an
accumulating one. This also fixed #2 indirectly — the chunk_size fix
couldn't be verified until the duplicate-corrupted index was cleared.

### 4. A deliberately-ambiguous classifier rule couldn't be made confident

**Symptom:** `wrong_tool_selected` traces were correctly flagged as
`orchestration`-bucket candidates, but only ever at confidence 0.5 — low
enough to always fall through to the (slower, quota-costly) LLM judge.

**Investigation:** Read the rule's own code comment, which explained the
ambiguity directly: a legitimate `lookup_date` tool call looks identical,
from the trace alone, to an incorrect one. The rule was *correctly*
uncertain — it had no way to know what tool a query actually needed.

**Root cause:** The trace schema had no field capturing what the correct
tool *should have been* — only what was actually invoked. The information
needed to resolve the ambiguity existed (the injector's own docstring
names the correct tool) but was never written into the trace.

**Fix:** Added `expected_tool` to `TraceRecord`, populated it in
`inject_wrong_tool_selected()`, and updated the classifier rule to check
it: when `expected_tool` disagrees with the invoked tool, confidence
jumps to 0.95 and the LLM judge is skipped entirely. Traces without
`expected_tool` (i.e. real production traces, which won't have this
label) fall through to the original ambiguous behavior unchanged —
the fix only sharpens the rule when ground truth is actually available.

### 5. Two independent index caches collided mid-batch

**Symptom:** Batch trace generation across three phases (clean queries,
canonical failures, unlabeled variants) crashed partway through with
`chromadb.errors.NotFoundError: Collection [...] does not exist` — a
collection that had existed moments earlier for the same process run.

**Investigation:** Traced which modules called `build_index()`, given
fix #3 made every call to it delete-then-recreate the collection.

**Root cause:** `agent.py` and `failure_inject.py` each maintained their
own independent `_index` global and their own lazy `build_index()` call.
When the second module lazy-loaded its index (partway through the batch),
it deleted the collection the first module's already-instantiated index
object was still holding a live reference to — breaking every subsequent
query through that first object.

**Fix:** Consolidated to a single shared `get_index()` in `agent.py`;
`failure_inject.py` now imports and calls that instead of maintaining a
second independent cache. Exactly one process-wide index, built exactly
once per process, regardless of which module needs it first.

---

**Takeaway:** every one of these bugs produced a plausible-looking but
wrong number (identical RAGAS scores, an unreachable failure mode, a
duplicated index, a permanently-uncertain classifier rule, a crash that
looked like flakiness). None of them were fixed by tuning around the
symptom — each required pulling up the actual underlying data (a raw
trace, a raw chunk, a raw retrieval result) and checking it against what
it was supposed to represent. That's the core discipline this project
was built to practice.



## Interview demo script (~2 min)

1. Customers rarely say "my retrieval is bad" — they say "the bot gave a
   wrong answer." First job is figuring out which layer actually failed.
2. Click a trace with high faithfulness but low `context_precision` —
   "this is a retrieval problem, not a model problem."
3. Click the `tool_call_loop` trace — "retrieval metrics are irrelevant
   here; the tool-call trace shows a loop. A bigger model wouldn't fix
   this."
4. Point at the suggested-fix panel pulling from the taxonomy — "the tool
   doesn't just classify, it recommends the next concrete change."
