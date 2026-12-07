"""Rung 1, compaction: finished tool data → a short reference the agent can follow back. No LLM.

Po's design (2026-12-01): recomputed from the record on every call, so nothing is stored: the same record gives the
same references, and once compacted the request's opening stays the same from call to call. It works on copies; the
record's own items are never edited. The last KEEP_RECENT items are left raw (budget/units.py)."""
import config
from agent import ToolCall, ToolResult

from .units import raw_tail_start

FILE = "File content from {file_path}. Re-read if needed."
# results whose content is replaced: the READ side. Placeholders are filled from the call's arguments.
TOOLRESULT_COMPACTION_RULES = {
    "read_text_file": FILE,
    "read_csv_file": FILE,
    "read_excel_file": FILE,
    "read_media_file": FILE,
    "grep": "Grep for {pattern} in {file_path} processed. Re-run if needed.",
    "search_web": "Search results processed. Query: {query}. Re-search if needed.",
}
# calls whose arguments are replaced: the WRITE side. argument → what it becomes.
TOOLCALL_COMPACTION_RULES = {
    "write_file": {"content": "[Content saved to file]"},
}


class _Args(dict):
    def __missing__(self, key):                       # a placeholder the call didn't carry
        return "unknown"


def is_error(result) -> bool:
    """A failed tool: an error status, or (the lab's tools' convention) a reply that starts with "Error"."""
    return result.status == "error" or (isinstance(result.content, str) and result.content.startswith("Error"))


def compact_item(item, args_by_id: dict, failed: set = frozenset()):
    """The compacted copy of one item, or the item itself if no rule applies. Po's revision (2026-12-01): an error
    is never relabelled, and a write whose result failed keeps its content (nothing was saved to read back)."""
    if isinstance(item, (ToolCall, ToolResult)) and item.tool_call_id in failed:
        return item
    if isinstance(item, ToolCall) and item.name in TOOLCALL_COMPACTION_RULES:
        swapped = {k: v for k, v in TOOLCALL_COMPACTION_RULES[item.name].items() if k in item.arguments}
        return item.model_copy(update={"arguments": {**item.arguments, **swapped}}) if swapped else item
    if isinstance(item, ToolResult) and item.name in TOOLRESULT_COMPACTION_RULES:
        args = _Args(args_by_id.get(item.tool_call_id, {}))
        if "file_path" not in args and "path" in args:
            args["file_path"] = args["path"]
        return item.model_copy(update={"content": TOOLRESULT_COMPACTION_RULES[item.name].format_map(args)})
    return item


def apply_compaction(context, request, keep_recent: int | None = None) -> None:
    """One pass: a call comes before its result, so remember each call's arguments by id, then compact."""
    keep = config.KEEP_RECENT if keep_recent is None else keep_recent
    start = raw_tail_start(request.contents, keep)
    failed = {i.tool_call_id for i in request.contents if isinstance(i, ToolResult) and is_error(i)}
    args_by_id, out = {}, []
    for i, item in enumerate(request.contents):
        if isinstance(item, ToolCall):
            args_by_id[item.tool_call_id] = item.arguments
        out.append(compact_item(item, args_by_id, failed) if i < start else item)
    request.contents = out
