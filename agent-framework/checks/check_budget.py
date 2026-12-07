"""A context budget (sliding window): the done-when checks.   python -m checks.check_budget

Po's spec (2026-11-30): the budget lives in config (a 1M window, cut at about 50%, the rest left for the reply), read
before every LLM call; over it, a sliding window sends the user's question plus the last 20 items; the record keeps
everything; the count shows on the web page. Design: its own abstraction (budget/), plugged in as a before_llm
callback whose cutting technique is a parameter.
"""
import asyncio
import copy

from starlette.testclient import TestClient

import config
from agent import ListTracer, LlmClient, LlmRequest, Message, RunRecord, ToolCall, ToolResult, set_tracer
from budget import SLIDING_WINDOW as BUDGET, count_tokens
from main import build_agent, explore
from web.server import build_app


def check(n, name: str, ok: bool, detail: str = "") -> None:
    print(f"{'🟩' if ok else '🟥'} {n} · {name}" + (f"\n     {detail}" if detail else ""))


def long_record(steps: int = 25, size: int = 400) -> RunRecord:
    """A question, then `steps` tool calls each with a bulky result: 1 + 2·steps items."""
    r = RunRecord()
    r.add(Message(execution_id=r.execution_id, author="user", content="Which candidate fits the role best?"))
    for i in range(steps):
        r.add(ToolCall(execution_id=r.execution_id, tool_call_id=f"c{i}", name="read_file", arguments={"n": i}))
        r.add(ToolResult(execution_id=r.execution_id, tool_call_id=f"c{i}", name="read_file",
                         content=f"file {i}: " + "lorem ipsum " * size))
    return r


def cut(record: RunRecord) -> LlmRequest:
    request = LlmRequest.from_record(record, ["You are a helpful assistant."], [])
    asyncio.run(BUDGET(record, request))
    return request


# 1 · each call's count (instructions, contents, tools) on the web page, next to the provider's own count
config.CONTEXT_WINDOW, config.BUDGET_SHARE = 1_000_000, 0.5     # the sliding window's settings
client = TestClient(build_app(build_agent(budget=BUDGET)))
spans = client.post("/api/chat", json={"message": "What is 1234 * 5678, plus 10?"}).json()["spans"]
cards = [s["attributes"] for s in spans if s["operation"] == "budget"]
replies = [s["attributes"].get("gen_ai.usage.input_tokens") for s in spans if s["operation"] == "chat"]
check(1, "every LLM call shows its token count on the web page",
      len(cards) == len(replies) > 0,
      " · ".join(f"call {i + 1}: ours {c['lab.budget.tokens']:,}, provider {p}" for i, (c, p) in enumerate(zip(cards, replies))))

# 2 · under the budget, the request goes out exactly as built
record = long_record(steps=3)
request = LlmRequest.from_record(record, ["You are a helpful assistant."], [])
before = copy.deepcopy(LlmClient._build_messages(request))
asyncio.run(BUDGET(record, request))
check(2, "under the budget, the request sent is exactly the one built",
      LlmClient._build_messages(request) == before,
      f"{count_tokens(request):,} tokens ≤ {config.token_budget():,}: {len(request.contents)} items, unchanged")

# 3 · over the budget: the latest question + the last N, nothing else but the calls their results need (Po's revision)
def valid(messages: list[dict]) -> bool:
    """Every tool message answers a call made earlier in what's sent (what OpenAI-style APIs require)."""
    seen = set()
    for m in messages:
        seen |= {c["id"] for c in m.get("tool_calls", [])}
        if m["role"] == "tool" and m["tool_call_id"] not in seen:
            return False
    return True


config.CONTEXT_WINDOW = 4_000                     # budget 2,000 tokens for these
record = long_record()
request = cut(record)
offline = request.contents == [record.items[0]] + record.items[-config.WINDOW_ITEMS:]

r = RunRecord()                                   # one reply asking for three tools at once, window 4
r.add(Message(execution_id=r.execution_id, author="user", content="Compute three things. " + "x " * 3000))
for i in "abc":
    r.add(ToolCall(execution_id=r.execution_id, tool_call_id=i, name="add", arguments={"a": 1, "b": 2}))
for i in "abc":
    r.add(ToolResult(execution_id=r.execution_id, tool_call_id=i, name="add", content=3))
config.WINDOW_ITEMS = 4
parallel = cut(r)
together = valid(LlmClient._build_messages(parallel)) and len(parallel.contents) == 7

chat = long_record(steps=10)                      # a chat: turn 2's question, then its own work
chat.add(Message(execution_id=chat.execution_id, author="user", content="And who has the most Python?"))
chat.add(ToolCall(execution_id=chat.execution_id, tool_call_id="q2", name="read_file", arguments={}))
chat.add(ToolResult(execution_id=chat.execution_id, tool_call_id="q2", name="read_file", content="…"))
config.WINDOW_ITEMS = 1
sent = cut(chat).contents
latest = sent[0].content == "And who has the most Python?" and chat.items[0] not in sent and valid(
    LlmClient._build_messages(LlmRequest(contents=sent)))

config.CONTEXT_WINDOW, config.WINDOW_ITEMS = 4_000, 2     # a live run small enough to cut: budget 2,000, keep 2
tracer = set_tracer(ListTracer())
result = asyncio.run(explore("hiring.zip", "List every file in the attachment, read each one, then say which "
                                           "candidate has the most years of Python experience.", budget=BUDGET))
log = [s.attributes for s in tracer.trace(result.trace_id) if s.operation == "budget"]
cuts = [e for e in log if e["lab.budget.cut"]]
live = bool(cuts) and result.output is not None and all(e["lab.budget.items_sent"] >= 1 + config.WINDOW_ITEMS for e in cuts)
check(3, "over the budget, the request holds the latest question and the last N items, calls kept with results",
      offline and together and latest and live,
      f"single run: 51 items → {len(request.contents)} (question + last 20): {offline} · "
      f"3 parallel calls, N 4: {len(parallel.contents)} items sent, every result with its call: {together} · "
      f"chat, N 1: turn 2's question pinned, turn 1's gone, result with its call: {latest}\n     "
      f"live, N 2: {len(cuts)} of {len(log)} calls cut, sent {[e['lab.budget.items_sent'] for e in cuts]} items; "
      f"answer {str(result.output)[:60]!r}\n     counts per call: {[e['lab.budget.tokens'] for e in log]}")

# 4 · after the run, the record still holds every item, cut or not
calls = [i for i in result.record.items if isinstance(i, ToolCall)]
whole = (len(result.record.items) >= max(e["lab.budget.items"] for e in log)
         and all(result.record.result_for(c) is not None for c in calls))
check(4, "after the run, the record still holds every item",
      whole, f"record {len(result.record.items)} items, {len(calls)} tool calls each with its result; "
             f"largest request sent {max(e.get('lab.budget.items_sent', e['lab.budget.items']) for e in log)} items")

# 5 · budget and N are settings: the same callback, new values, new behaviour, no change to the agent loop
config.CONTEXT_WINDOW, config.BUDGET_SHARE, config.WINDOW_ITEMS = 1_000_000, 0.5, 20
record = long_record()
a = len(cut(record).contents)
config.CONTEXT_WINDOW = 4_000
b = len(cut(record).contents)
config.WINDOW_ITEMS = 5
c = len(cut(record).contents)
check(5, "the budget and N are settings, changed without touching the agent loop",
      (a, b, c) == (51, 21, 7),
      f"1M window: {a} items sent · 4k window: {b} · and N = 5: {c} (5 + the question + a result's call)")
