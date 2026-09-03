"""
Day 1, hour 2-4.

Plain top-k retrieval + generation query engine. Get this working end to
end on 3-4 CLEAN queries before touching agent.py or failure_inject.py —
you need a known-good baseline to compare failures against.
"""
from src.ingest import build_index
from src.schemas import RetrievedChunk, TraceRecord

from llama_index.core import Settings
from llama_index.llms.ollama import Ollama

Settings.llm = Ollama(model="qwen2.5:7b", request_timeout=120.0)
# TODO: point this at Ollama for early dev, then swap to Groq
# (see .env.example for GROQ_API_KEY) once you want faster/more reliable
# generation for the judge and demo runs.


def run_query(index, query: str, top_k: int = 3) -> TraceRecord:
    """Run a single query through the baseline pipeline and return a
    structured TraceRecord (no tool calls — that's agent.py's job)."""
    query_engine = index.as_query_engine(similarity_top_k=top_k)
    response = query_engine.query(query)

    chunks = [
        RetrievedChunk(
            chunk_id=node.node_id,
            text=node.get_content(),
            score=node.score or 0.0,
            doc_date=node.metadata.get("date"),
        )
        for node in response.source_nodes
    ]

    return TraceRecord(
        query=query,
        retrieved_chunks=chunks,
        final_answer=str(response),
    )


if __name__ == "__main__":
    index = build_index()
    trace = run_query(index, "To request vacation, submit a request to your manager at least how many days before? Effective Date: January 15, 2023")
    print(trace.model_dump_json(indent=2))
