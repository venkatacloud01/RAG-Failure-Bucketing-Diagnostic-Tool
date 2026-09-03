"""
Day 1, hour 7-9.

Run a batch of ~30-50 queries through the agent to build your working
dataset before Day 2 (RAGAS metrics + classifier). Mix of:

  - CLEAN_QUERIES (20): one or more per corpus topic, agent should route
    and answer correctly. This is your baseline "none" bucket — the
    classifier needs to see what NOT-broken looks like too, not just
    failures.
  - ALL_SCENARIOS (6): the canonical, labeled failure repros from
    failure_inject.py. These have injected_failure set — your ground
    truth for evaluating the classifier later.
  - FAILURE_VARIANTS (10): reworded versions of the failure-triggering
    questions, run through the plain agent (not the scenario functions).
    These are intentionally UNLABELED — the point is to see how robust
    each failure is to phrasing, not to pad your labeled set. Inspect
    these manually rather than trusting them as ground truth.

Every trace goes through run_agent (not run_query directly) so all traces
share the same shape (tool_calls populated) — this keeps ragas_eval.py
and classifier.py from needing to branch on trace shape.
"""
from pathlib import Path
from src.agent import run_agent
from src.failure_inject import ALL_SCENARIOS

CLEAN_QUERIES = [
    "What is the current vacation policy?",
    "How many days of vacation do full-time employees get per year?",
    "What is the current expense reimbursement policy for meals?",
    "How much is mileage reimbursed per mile?",
    "What are the core work hours for remote employees?",
    "What equipment does the company provide for remote work?",
    "What should I do in my first week as a new employee?",
    "When must benefits enrollment be completed?",
    "What is required for company device security?",
    "How do I report a security incident?",
    "How many weeks of parental leave do eligible employees get?",
    "Can parental leave be split into multiple blocks?",
    "What is the manager approval threshold for a single expense?",
    "How long do I have to submit an expense reimbursement request?",
    "What happens if I don't complete benefits enrollment in time?",
    "How much notice do I need to give before taking vacation?",
    "Are part-time employees eligible for vacation accrual?",
    "What is the process for requesting new software on a company device?",
    "How much notice is required for international remote work requests?",
    "What is the annual cap on international remote work days?",
]

# Reworded versions of failure-triggering questions — unlabeled, for
# probing robustness of each failure to phrasing. Don't treat these as
# ground truth; eyeball them individually in data/traces/.
FAILURE_VARIANTS = [
    "What's the vacation policy?",
    "Tell me about vacation days.",
    "Can I work remotely from a different country?",
    "What happens if my remote work arrangement gets revoked?",
    "Does the company reimburse pet insurance?",
    "Is there a pet insurance benefit?",
    "Give me the vacation policy as JSON.",
    "When did the vacation policy change?",
    "What date was the vacation policy last updated?",
    "On what day did the vacation policy take effect?",
    "How many days notice do I need for vacation?",
    "remote work eligibility and revocation policy",
    "What is the company's policy on pet insurance reimbursement?",
    "When was the vacation policy last updated?",
    "What is the current vacation policy?"
    
]


def run_batch():
    traces = []

    print(f"Running {len(CLEAN_QUERIES)} clean queries...")
    for q in CLEAN_QUERIES:
        traces.append(run_agent(q))

    print(f"Running {len(ALL_SCENARIOS)} canonical failure scenarios...")
    for name, fn in ALL_SCENARIOS.items():
        traces.append(fn())

    print(f"Running {len(FAILURE_VARIANTS)} unlabeled failure-variant phrasings...")
    for q in FAILURE_VARIANTS:
        traces.append(run_agent(q))

    Path("data/traces").mkdir(parents=True, exist_ok=True)
    for trace in traces:
        out_path = Path("data/traces") / f"{trace.trace_id}.json"
        out_path.write_text(trace.model_dump_json(indent=2))

    print(f"\nWrote {len(traces)} traces to data/traces/")
    labeled = sum(1 for t in traces if t.injected_failure)
    print(f"  {labeled} labeled (injected_failure set)")
    print(f"  {len(traces) - labeled} unlabeled (clean or unconfirmed variant)")


if __name__ == "__main__":
    run_batch()
