"""Callbacks: the done-when checks.   python -m checks.check_callbacks

Po's scope (2026-11-29): the four callback points, each logging to the web page; no approval or compression yet.
So done-when 1 (approval) and 3 (compression) are out of scope. The contract behind 2 and 5 is checked with
test-only callbacks defined here (a stub that answers in a tool's place, two competing callbacks), not features.
Since 2026-12-01 (Po's call) the page's view of a run comes from tracing, not from logging callbacks: P checks the
spans; the callback contract (2c, 4, 5) is unchanged.
"""
import asyncio

from starlette.testclient import TestClient

from agent import Agent
from main import CALC, build_agent
from toolbox.relevant_search import search_web
from web.server import build_app

TOOLS = CALC + [search_web]

QUESTION = "What is 1234 * 5678, plus 10?"


def check(n, name: str, ok: bool, detail: str = "") -> None:
    print(f"{'🟩' if ok else '🟥'} {n} · {name}" + (f"\n     {detail}" if detail else ""))


# P · Po's spec: every LLM call and tool call shows on the web page, where it happened (now: as spans)
client = TestClient(build_app(build_agent()))
reply = client.post("/api/chat", json={"message": QUESTION}).json()
spans = reply["spans"]
root = next(s for s in spans if s["parent_id"] is None)
top = [s["operation"] for s in spans if s["parent_id"] == root["span_id"]]
calls = [s for s in spans if s["operation"] == "chat" and s["parent_id"] == root["span_id"]]
tools_after_a_call = all("chat" in top[:i] for i, op in enumerate(top) if op == "execute_tool")
check("P", "every LLM call and tool call shows on the page, in order, inside its run",
      root["operation"] == "invoke_agent" and len(calls) == reply["steps"] > 0 and "execute_tool" in top
      and tools_after_a_call,
      " → ".join(top))

# 4 · adding or removing callbacks is construction only; sync and async both work
ran = []


def sync_watch(context, call):
    ran.append("sync")


async def async_watch(context, result):
    ran.append("async")


agent = build_agent()
plain = Agent(model=agent.model, tools=TOOLS, instructions=agent.instructions)          # the same agent, no callbacks
plain_run = asyncio.run(plain.run(QUESTION))
hooked = Agent(model=agent.model, tools=TOOLS, instructions=agent.instructions,
               before_tool_callbacks=[sync_watch], after_tool_callbacks=[async_watch])
hooked_run = asyncio.run(hooked.run(QUESTION))
check(4, "callbacks are a constructor change; sync and async callbacks both run",
      ("7,006,662" in str(plain_run.output) or "7006662" in str(plain_run.output))
      and plain_run.record.state == {} and {"sync", "async"} <= set(ran),
      f"without callbacks: answer {str(plain_run.output)[:50]!r}, state {plain_run.record.state} · "
      f"with a sync and an async one: ran {sorted(set(ran))}")


# 2 (contract) · a before_tool value skips the tool; the model reads it; the run carries on to an answer
def refuse_multiply(context, call):
    return "User denied execution of multiply" if call.name == "multiply" else None


ran = []
agent = build_agent()
original = agent.local_tools[2].func
agent.local_tools[2].func = lambda a, b: ran.append("multiply") or original(a, b)
agent.before_tool_callbacks.insert(0, refuse_multiply)
try:
    denied = asyncio.run(agent.run("Use the multiply tool to compute 12 * 3. If it is refused, say so."))
finally:
    agent.local_tools[2].func = original                 # put the shared tool back
results = [i for i in denied.record.items if getattr(i, "name", "") == "multiply" and i.type == "tool_result"]
check("2c", "a value from before_tool skips the tool, reaches the model, and the run ends in an answer",
      not ran and results and results[0].content.startswith("User denied") and denied.output is not None,
      f"multiply ran: {bool(ran)} · model received: {results[0].content if results else None!r} · "
      f"answer: {str(denied.output)[:70]!r}")


# 5 · two callbacks at one point: the first that returns a value decides; the second doesn't run
calls = []


def first(context, call):
    calls.append("first")
    return "cached: 42"


def second(context, call):
    calls.append("second")
    return "from second"


agent = Agent(model=build_agent().model, tools=TOOLS, before_tool_callbacks=[first, second],
              instructions="Use the multiply tool to compute 6 * 7, then answer.")
early = asyncio.run(agent.run("6 * 7?"))
res = [i for i in early.record.items if i.type == "tool_result"]
check(5, "Early Exit: the first value wins, the second callback never runs",
      calls and set(calls) == {"first"} and res and res[0].content == "cached: 42",
      f"callbacks called: {calls} · result the model saw: {res[0].content if res else None!r}")

print("⬜ 1 · approval of dangerous tools · out of scope (Po: later)")
print("⬜ 3 · search results compressed to the relevant passages · out of scope (Po: later)")
