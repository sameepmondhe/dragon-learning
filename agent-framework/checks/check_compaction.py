"""Compact first, summarise last: the done-when checks.   python -m checks.check_compaction

Po's spec (2026-12-01): at 60% of the window, counted on what's about to be sent and recounted after each cut;
rung 1 compaction with no LLM, tool data → a line naming the file or query; still over, rung 2 summarisation with the
agent's own model and a structured prompt, a bookmark so nothing is summarised twice; both leave the last 5 items raw,
a question, call and result never split; the summary in the instructions. Design: compaction recomputed every call
(nothing stored), the summary and its bookmark in state. Reference wording from a table, and write_file added so a
write call can be compacted: Claude's picks, Po's to change.
Revision (after review 1): summarise from the raw items, not the compacted ones; a failed summary keeps its bookmark;
errors are never relabelled (an error result stays as it is, and a failed write keeps its content).
"""
import asyncio
import copy
from types import SimpleNamespace

import config
from agent import ListTracer, LlmClient, LlmRequest, Message, RunRecord, ToolCall, ToolResult, set_tracer, tree_text
from budget import count_tokens, create_optimizer_callback
from budget.ladder import CompactThenSummarise
from main import explore


def check(n, name: str, ok: bool, detail: str = "") -> None:
    print(f"{'🟩' if ok else '🟥'} {n} · {name}" + (f"\n     {detail}" if detail else ""))


class FakeLlm:
    """Stands in for the summariser: counts calls and keeps what each was asked to summarise."""
    def __init__(self):
        self.asked = []

    async def generate(self, request):
        self.asked.append(request.instructions[0])
        msg = SimpleNamespace(content=f"Key findings: summary #{len(self.asked)}")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def add(r, item_type, **kw):
    item = item_type(execution_id=r.execution_id, **kw)
    r.add(item)
    return item


def research_record(reads: int = 6, size: int = 600) -> RunRecord:
    """A question, then file reads and searches with bulky results, then a write carrying a long report."""
    r = RunRecord()
    add(r, Message, author="user", content="Who is the strongest candidate?")
    for i in range(reads):
        name, args = (("read_excel_file", {"file_path": f"cv_{i}.xlsx"}) if i % 2 == 0
                      else ("search_web", {"query": f"candidate {i} reviews"}))
        add(r, ToolCall, tool_call_id=f"c{i}", name=name, arguments=args)
        add(r, ToolResult, tool_call_id=f"c{i}", name=name, content=f"data {i}: " + "row " * size)
    add(r, ToolCall, tool_call_id="w", name="write_file", arguments={"file_path": "report.md", "content": "x" * 8000})
    add(r, ToolResult, tool_call_id="w", name="write_file", content="Wrote 8,000 characters to report.md")
    for i in range(3):                                  # three recent steps, left raw
        add(r, ToolCall, tool_call_id=f"r{i}", name="read_text_file", arguments={"file_path": f"notes_{i}.txt"})
        add(r, ToolResult, tool_call_id=f"r{i}", name="read_text_file", content=f"notes {i}: " + "line " * size)
    return r


def send(record, llm, instructions=("You explore files.",)):
    request = LlmRequest.from_record(record, list(instructions), [])
    asyncio.run(create_optimizer_callback(CompactThenSummarise(llm))(record, request))
    return request


def budget_between(request_tokens_full: int, share: float) -> None:
    config.CONTEXT_WINDOW, config.BUDGET_SHARE = int(request_tokens_full / share), share


# 1 · under the budget, the request matches the uncut one, call after call
config.CONTEXT_WINDOW, config.BUDGET_SHARE = 1_000_000, 0.6
record, llm = research_record(), FakeLlm()
same = []
for step in range(3):
    uncut = LlmClient._build_messages(LlmRequest.from_record(record, ["You explore files."], []))
    same.append(LlmClient._build_messages(send(record, llm)) == uncut)
    add(record, ToolCall, tool_call_id=f"n{step}", name="read_text_file", arguments={"file_path": "a.txt"})
    add(record, ToolResult, tool_call_id=f"n{step}", name="read_text_file", content="short")
check(1, "under the budget, the request matches the uncut one, call after call",
      all(same) and not llm.asked, f"3 calls under {config.token_budget():,} tokens: identical {same}, summariser calls 0")

# 2, 3 · over the budget, compaction: references naming file or query; a write's content swapped
record, llm = research_record(), FakeLlm()
full = count_tokens(LlmRequest.from_record(record, ["You explore files."], []))
config.CONTEXT_WINDOW, config.BUDGET_SHARE = int(full * 0.5 / 0.6), 0.6     # budget: half the full request
request = send(record, llm)
by_id = {i.tool_call_id: i for i in request.contents if isinstance(i, ToolResult)}
calls = {i.tool_call_id: i for i in request.contents if isinstance(i, ToolCall)}
refs = (by_id["c0"].content == "File content from cv_0.xlsx. Re-read if needed."
        and by_id["c1"].content == "Search results processed. Query: candidate 1 reviews. Re-search if needed.")
raw_tail = all(by_id[f"r{i}"].content.startswith(f"notes {i}") for i in (1, 2))
check(2, "over the budget, earlier reads and searches are references naming the file or query; recent ones raw",
      refs and raw_tail and not llm.asked,
      f"{full:,} → {count_tokens(request):,} tokens (budget {config.token_budget():,}), summariser calls "
      f"{len(llm.asked)} · c0: {by_id['c0'].content!r} · c1: {by_id['c1'].content!r} · last two reads raw: {raw_tail}")
check(3, "a tool call carrying content to save is sent with that content replaced by a reference",
      calls["w"].arguments == {"file_path": "report.md", "content": "[Content saved to file]"},
      f"write_file arguments sent: {calls['w'].arguments}")

# 4 · summarisation only when compaction isn't enough: question + recent raw, summary in the instructions, bookmark
record, llm = research_record(), FakeLlm()
for i in range(8):                                    # the agent's own long reasoning: nothing for compaction
    add(record, Message, author="llm", content=f"thinking {i}: " + "because " * 400)
add(record, ToolCall, tool_call_id="t", name="read_text_file", arguments={"file_path": "last.txt"})
add(record, ToolResult, tool_call_id="t", name="read_text_file", content="the last result")
compacted = LlmRequest.from_record(record, ["You explore files."], [])
from budget import apply_compaction
apply_compaction(record, compacted)
budget_between(count_tokens(compacted) * 0.5, 0.6)  # compaction alone can't get under
r1 = send(record, llm)
first = (len(llm.asked) == 1 and r1.contents[0].content == "Who is the strongest candidate?"
         and r1.contents[-1].content == "the last result" and r1.instructions[-1].startswith("[Previous work summary]"))
again = send(record, llm)                             # nothing new slid out: the summary is reused, no LLM call
reused = len(llm.asked) == 1 and again.instructions == r1.instructions
add(record, Message, author="llm", content="thinking 8: " + "because " * 400)
add(record, ToolCall, tool_call_id="u", name="read_text_file", arguments={"file_path": "next.txt"})
add(record, ToolResult, tool_call_id="u", name="read_text_file", content="next result")
send(record, llm)
bookmark = (len(llm.asked) == 2 and "thinking 0" not in llm.asked[1].split("Execution History:")[1]
            and "summary #1" in llm.asked[1])
check(4, "summarisation only when compaction leaves it over; question and recent items raw; summary in instructions",
      first and reused and bookmark and len(r1.contents) <= 1 + config.KEEP_RECENT + 1,
      f"first: 1 summariser call, sent {len(r1.contents)} items (question + raw tail), summary in instructions: "
      f"{first} · next call, nothing new: reused, no call: {reused} · after 3 more items: 2nd call summarises only "
      f"the new stretch, folding in summary #1: {bookmark}")

# 5 · after the run, the record holds every original item (offline, then a live run where both rungs fire)
before = copy.deepcopy(research_record().items)
record, llm = RunRecord(), FakeLlm()
for item in before:
    record.add(item.model_copy(update={"execution_id": record.execution_id}))
snapshot = [i.model_dump() for i in record.items]
budget_between(1000, 0.6)
send(record, llm)
offline = [i.model_dump() for i in record.items] == snapshot

config.CONTEXT_WINDOW, config.BUDGET_SHARE, config.KEEP_RECENT = 5_000, 0.6, 5   # budget 3,000 tokens, live
tracer = set_tracer(ListTracer())
result = asyncio.run(explore("hiring.zip", "List every file in the attachment, read each one, then say which "
                                           "candidate has the most years of Python experience."))
budget_spans = [s for s in tracer.trace(result.trace_id) if s.operation == "budget"]
calls_made = [i for i in result.record.items if isinstance(i, ToolCall)]
whole = all(result.record.result_for(c) is not None for c in calls_made) and all(
    not str(i.content).startswith(("File content from", "Search results processed"))
    for i in result.record.items if isinstance(i, ToolResult))
check(5, "after the run, the record holds every original item",
      offline and whole and result.output is not None and not str(result.output).startswith("Error"),
      f"offline: record unchanged after a cut: {offline} · live: {len(result.record.items)} items, "
      f"{len(calls_made)} calls each with its original result, none compacted in the record: {whole}\n     "
      f"live budget spans:\n" + tree_text([s for s in tracer.trace(result.trace_id)
                                             if s.operation == "budget" or s.parent_id in {b.span_id for b in budget_spans}]) +
      f"\n     answer {str(result.output)[:90]!r}")


# R · Po's revision: the summariser reads raw data; a failure keeps the bookmark; errors are never relabelled
class BrokenLlm(FakeLlm):
    async def generate(self, request):
        self.asked.append(request.instructions[0])
        return Message(execution_id="", author="llm", content="Error: APIConnectionError")


config.KEEP_RECENT = 5
record = research_record()
for i in range(8):
    add(record, Message, author="llm", content=f"thinking {i}: " + "because " * 400)
compacted = LlmRequest.from_record(record, ["You explore files."], [])
apply_compaction(record, compacted)
budget_between(count_tokens(compacted) * 0.5, 0.6)
llm = FakeLlm()
send(record, llm)
history = llm.asked[0].split("Execution History:")[1]
raw_data = "data 0: row" in history and "File content from" not in history

broken, record2 = BrokenLlm(), research_record()
for i in range(8):
    add(record2, Message, author="llm", content=f"thinking {i}: " + "because " * 400)
sent = send(record2, broken)
memo = record2.state["summary"]
kept = (memo["upto"] == -1 and memo["failures"] == 1 and len(sent.contents) == len(record2.items)
        and not any(t.startswith("[Previous work summary]") for t in sent.instructions))
retry = send(record2, llm)                            # the next call tries again, from the same bookmark
retried = "data 0: row" in llm.asked[-1] and record2.state["summary"]["upto"] > -1

r = RunRecord()
add(r, Message, author="user", content="Read and save.")
add(r, ToolCall, tool_call_id="m", name="read_text_file", arguments={"file_path": "missing.txt"})
add(r, ToolResult, tool_call_id="m", name="read_text_file", content="Error: File not found: missing.txt.")
add(r, ToolCall, tool_call_id="w", name="write_file", arguments={"file_path": "/etc/x", "content": "y" * 4000})
add(r, ToolResult, tool_call_id="w", name="write_file", status="error", content="Error: outside the workspace")
add(r, ToolCall, tool_call_id="ok", name="read_text_file", arguments={"file_path": "a.txt"})
add(r, ToolResult, tool_call_id="ok", name="read_text_file", content="fine " * 2000)
for i in range(5):                                    # five later items: everything above is outside the raw tail
    add(r, Message, author="llm", content=f"step {i}")
req = LlmRequest.from_record(r, ["x"], [])
apply_compaction(r, req)
items = {(i.type, getattr(i, "tool_call_id", None)): i for i in req.contents}
errors = (items[("tool_result", "m")].content.startswith("Error: File not found")
          and items[("tool_call", "w")].arguments["content"] == "y" * 4000
          and items[("tool_result", "ok")].content == "File content from a.txt. Re-read if needed.")
check("R", "revision: summaries from raw data · a failed summary keeps its bookmark · errors never relabelled",
      raw_data and kept and retried and errors,
      f"summariser saw raw file data, no references: {raw_data} · on failure: bookmark kept at -1, request sent "
      f"compacted and whole, no summary: {kept}; next call retried from it: {retried} · failed read kept its error, "
      f"failed write kept its content, a good read compacted: {errors}")
