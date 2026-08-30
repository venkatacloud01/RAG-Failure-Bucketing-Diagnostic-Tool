"""
Day 1, hour 4-6.

Wraps pipeline.py in a LangGraph state graph with 2 tools so that
ORCHESTRATION failures (wrong tool picked, tool-call loops) become
possible to reproduce. A single-call RAG pipeline can't have a routing
bug by definition — this is why the agent layer exists.

The router below is DELIBERATELY naive (keyword matching). That's not a
bug to fix — it's what makes wrong_tool_selected reproducible in
failure_inject.py (hour 6-7). Don't "improve" it until you're building
the fix demo later.
"""
from datetime import date
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END

from src.ingest import build_index
from src.pipeline import run_query
from src.schemas import TraceRecord, ToolCall

# Build the index once per process rather than once per query.
_index = None


def get_index():
    global _index
    if _index is None:
        _index = build_index()
    return _index


class AgentState(TypedDict):
    query: str
    tool_calls: list[ToolCall]
    final_answer: str


# Keyword list a real router would probably also use — the point isn't
# that keyword-matching is a bad idea, it's that THIS list is incomplete
# on purpose. "When was X last updated" needs document retrieval, not a
# calendar lookup, but it trips the "when" keyword below.
DATE_KEYWORDS = ["when", "what date", "what day"]


def route_query(state: AgentState) -> Literal["retrieve_docs", "lookup_date"]:
    """Naive router. Returns which node to call next based on keyword
    matching. See DATE_KEYWORDS comment above for the intentional gap."""
    query_lower = state["query"].lower()
    if any(kw in query_lower for kw in DATE_KEYWORDS):
        return "lookup_date"
    return "retrieve_docs"


def retrieve_docs_node(state: AgentState) -> AgentState:
    """Calls the baseline RAG pipeline and records the tool call."""
    index = get_index()
    trace = run_query(index, state["query"])
    tool_call = ToolCall(
        tool_name="retrieve_docs",
        input={"query": state["query"]},
        output=trace.final_answer,
    )
    return {
        "query": state["query"],
        "tool_calls": state["tool_calls"] + [tool_call],
        "final_answer": trace.final_answer,
    }


def lookup_date_node(state: AgentState) -> AgentState:
    """A second, unrelated tool that just returns today's date. Exists
    purely to create routing ambiguity — see route_query docstring."""
    today = date.today().isoformat()
    tool_call = ToolCall(
        tool_name="lookup_date",
        input={"query": state["query"]},
        output=today,
    )
    return {
        "query": state["query"],
        "tool_calls": state["tool_calls"] + [tool_call],
        "final_answer": f"Today's date is {today}.",
    }


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve_docs", retrieve_docs_node)
    graph.add_node("lookup_date", lookup_date_node)
    graph.add_conditional_edges(
        START,
        route_query,
        {"retrieve_docs": "retrieve_docs", "lookup_date": "lookup_date"},
    )
    graph.add_edge("retrieve_docs", END)
    graph.add_edge("lookup_date", END)
    return graph.compile()


def run_agent(query: str) -> TraceRecord:
    app = build_graph()
    result = app.invoke({"query": query, "tool_calls": [], "final_answer": ""})
    return TraceRecord(
        query=query,
        tool_calls=result["tool_calls"],
        final_answer=result["final_answer"],
    )


if __name__ == "__main__":
    # Clean case — should route to retrieve_docs correctly.
    trace = run_agent("What is the current vacation policy?")
    print("CLEAN CASE")
    print(trace.model_dump_json(indent=2))
    print()

    # Ambiguous case — should trip DATE_KEYWORDS and wrongly route to
    # lookup_date, even though the answer actually lives in a document.
    trace = run_agent("what day or time should i request for vaccation ?")
    print("AMBIGUOUS CASE (expect wrong_tool_selected)")
    print(trace.model_dump_json(indent=2))
