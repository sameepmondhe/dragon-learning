"""Rung 2, summarisation: only when compaction leaves the request over budget. Paid and lossy.

Po's design (2026-12-01): the summary and its bookmark live in the record's scratch pad, context.state["summary"],
so each call summarises only what slid out of the raw tail since the last one, folded into the summary so far, and
nothing is summarised twice. The same model as the agent. The latest question and the last KEEP_RECENT items are sent
raw; the summary goes into the instructions."""
import config
from agent import LlmRequest, Message, ToolCall, ToolResult
from agent.llm import as_text

from .units import latest_question, raw_tail_start

SUMMARY_PROMPT = """You are summarizing an AI agent's work progress, so it can continue without the full history.
{previous}Given the following execution history, write an updated summary with exactly these sections:
1. Key findings: important information discovered (names, numbers, file paths, URLs: keep them exact)
2. Tools used: the tools called and what each was used for
3. Current status: what has been accomplished and what remains to do
Be concise. Focus on information that will help the agent continue its work.

Execution History:
{history}"""
PREVIOUS = """The summary so far (fold it in; drop nothing that still matters):
{summary}

"""
SUMMARY_HEADER = "[Previous work summary]\n"


def format_history_for_summary(items: list) -> str:
    lines = []
    for item in items:
        if isinstance(item, Message):
            lines.append(f"[{item.author}]: {item.content[:500]}")
        elif isinstance(item, ToolCall):
            lines.append(f"[Tool Call]: {item.name}({item.arguments})")
        elif isinstance(item, ToolResult):
            lines.append(f"[Tool Result]: {item.name} -> {as_text(item.content)[:200]}")
    return "\n".join(lines)


async def generate_summary(llm_client, items: list, previous: str) -> str | None:
    """The updated summary, or None if the call failed or came back empty."""
    prompt = SUMMARY_PROMPT.format(previous=PREVIOUS.format(summary=previous) if previous else "",
                                   history=format_history_for_summary(items))
    eid = items[0].execution_id if items else ""
    reply = await llm_client.generate(LlmRequest(instructions=[prompt],
                                                 contents=[Message(execution_id=eid, author="user",
                                                                   content="Please summarize.")]))
    if isinstance(reply, Message):                     # the call failed
        return None
    try:
        return (reply.choices[0].message.content or "").strip() or None
    except (AttributeError, IndexError):
        return None


async def apply_summarisation(context, request, llm_client, keep_recent: int | None = None,
                              raw: list | None = None) -> str:
    """Summarise the stretch between the bookmark and the raw tail, then send: the summary (in the instructions),
    the latest question, the raw tail. Returns what happened: "updated", "reused", "failed" or "skipped".

    Po's revision (2026-12-01): `raw` is the request's contents before compaction, item for item, so the summariser
    reads the real data, not the references; a failed summary leaves the bookmark where it was and the request
    uncut, so nothing is lost and the next call tries again."""
    keep = config.KEEP_RECENT if keep_recent is None else keep_recent
    contents = request.contents
    source = raw if raw is not None and len(raw) == len(contents) else contents
    question = latest_question(contents)
    if question is None:
        return "skipped"
    start = raw_tail_start(contents, keep)
    memo = context.state.setdefault("summary", {"text": "", "upto": -1, "calls": 0, "failures": 0})
    new = [item for i, item in enumerate(source[:start]) if i > memo["upto"] and i != question]
    outcome = "reused"
    if new:                                            # something slid out of the tail since the last summary
        summary = await generate_summary(llm_client, new, memo["text"])
        if summary is None:                            # keep the bookmark; send the compacted request as it is
            memo["failures"] = memo.get("failures", 0) + 1
            return "failed"
        memo["text"], memo["upto"], outcome = summary, start - 1, "updated"   # the bookmark moves only now
        memo["calls"] += 1
    if not memo["text"]:
        return "skipped"
    request.instructions = request.instructions + [SUMMARY_HEADER + memo["text"]]
    request.contents = ([contents[question]] if question < start else []) + contents[start:]
    return outcome
