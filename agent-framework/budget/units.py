"""Where the raw tail starts. Po (2026-11-30, 2026-12-01): the last few items are sent as they are, and a question,
a tool call and its result are never split, so the tail reaches back to take in the call of any result inside it."""
from agent import Message, ToolCall, ToolResult


def latest_question(contents: list) -> int | None:
    """Index of the latest user message, the question being worked on."""
    return next((i for i in range(len(contents) - 1, -1, -1)
                 if isinstance(contents[i], Message) and contents[i].author == "user"), None)


def raw_tail_start(contents: list, keep: int) -> int:
    """The index from which contents[i:] is kept raw: the last `keep` items, widened so no result loses its call."""
    start = max(len(contents) - keep, 0) if keep > 0 else len(contents)
    call_at = {item.tool_call_id: i for i, item in enumerate(contents) if isinstance(item, ToolCall)}
    moved = True
    while moved:                                           # a call pulled in can't strand anything, but be sure
        moved = False
        for item in contents[start:]:
            if isinstance(item, ToolResult) and call_at.get(item.tool_call_id, start) < start:
                start, moved = call_at[item.tool_call_id], True
    return start
