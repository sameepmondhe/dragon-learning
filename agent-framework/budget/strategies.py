"""Ways to cut a request that's over budget. Each has the shape (context, request) -> None or a short note on what it
did: it changes request.contents in place and never touches the record (context.items). context.state is there for a
strategy that has to remember something between calls."""
import config
from agent import Message, ToolCall, ToolResult


def apply_sliding_window(context, request, window_size: int | None = None) -> None:
    """Keep the latest user question and the last window_size items, in their original order.

    Po's revision (2026-11-30): the latest question is the one pinned, so in a chat the turn being answered never
    slides out; and a tool call and its result go together, so a result in the window brings its call back in (the
    request may then hold a few more than window_size items: a whole unit is never split).
    window_size None → config.WINDOW_ITEMS, read at this call."""
    n = config.WINDOW_ITEMS if window_size is None else window_size
    contents = request.contents
    latest = next((i for i in range(len(contents) - 1, -1, -1)
                   if isinstance(contents[i], Message) and contents[i].author == "user"), None)
    if latest is None:                                      # no question to pin: change nothing
        return
    keep = set(range(max(len(contents) - n, 0), len(contents))) if n > 0 else set()
    keep.add(latest)
    call_at = {item.tool_call_id: i for i, item in enumerate(contents) if isinstance(item, ToolCall)}
    for i in list(keep):                                    # a result brings back its call
        item = contents[i]
        if isinstance(item, ToolResult) and item.tool_call_id in call_at:
            keep.add(call_at[item.tool_call_id])
    request.contents = [contents[i] for i in sorted(keep)]
