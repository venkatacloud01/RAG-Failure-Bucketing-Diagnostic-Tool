"""
Core data contracts for the diagnostic tool.

Everything downstream (RAGAS eval, classifier, dashboard) reads and writes
these shapes. Get this right on Day 1 hour 7 and the rest of the build
gets much easier.
"""
from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Literal, Optional
import uuid


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    score: float
    doc_date: Optional[str] = None  # populate this to enable recency-based
    # failure injection/detection (see failure_inject.py scenario 1)


class ToolCall(BaseModel):
    tool_name: str
    input: dict
    output: str


class TraceRecord(BaseModel):
    """One full query -> answer trace, logged after every run through the
    agent. This is the unit of analysis for the whole tool."""
    expected_tool: str | None = None # newly added field to capture the expected tool for wrong_tool_selected scenario
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    query: str
    retrieved_chunks: list[RetrievedChunk] = []
    tool_calls: list[ToolCall] = []
    final_answer: str
    ground_truth: Optional[str] = None

    # Set this when you deliberately trigger a failure_inject.py scenario.
    # It's your labeled ground truth — lets you eval the classifier itself
    # at the end (predicted bucket vs. injected_failure bucket).
    injected_failure: Optional[str] = None
    


class FailureClassification(BaseModel):
    """Output of the classifier (rule-based or LLM-judge) for one trace."""

    bucket: Literal["retrieval", "generation", "orchestration", "none"]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    suggested_fix: str
    supporting_metric: Optional[str] = None
    source: Literal["rule_based", "llm_judge"] = "rule_based"
