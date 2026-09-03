def tool_selection_correct(trace: dict) -> bool | None:
    """
    Pre-classification check: did the graph route to the expected tool
    for this query, independent of what that tool then returned?

    Returns:
        True  -> correct tool was invoked
        False -> wrong tool was invoked (this is your orchestration bug)
        None  -> not determinable from trace (e.g. no expected_tool label
                 available, or no tool was called at all), falls through
                 to LLM judge as before

    Reads `expected_tool` (set by failure_inject.py at trace-generation
    time) and derives `invoked_tool` from the first entry in tool_calls --
    there is no separate top-level `invoked_tool` field in the trace
    schema, it has to be pulled out of the tool_calls list.
    """
    expected_tool = trace.get("expected_tool")
    tool_calls = trace.get("tool_calls") or []
    actual_tool = tool_calls[0]["tool_name"] if tool_calls else None

    if expected_tool is None or actual_tool is None:
        return None

    return expected_tool == actual_tool
