"""Tracing (Po's call, 2026-12-01, the architecture walkthrough): the checks.   python -m checks.check_tracing

The spec: watching a run is not part of the run. A tracer in the core, spans in OpenTelemetry's shape with its GenAI
names (invoke_agent · chat · execute_tool), our own budget span with the summariser's chat inside it; record.state
keeps working memory only; content recorded only when asked; a broken sink never breaks a run. T1–T6 run offline, a
scripted model standing in for LiteLLM (so the tree is exact and free); L is one live question.
"""
import asyncio
import json
from types import SimpleNamespace as NS

import config
import agent.llm as llm_module
from agent import (Agent, ListTracer, LlmClient, LlmRequest, Message, RunRecord, ToolCall, ToolResult, Tracer,
                   set_tracer, tree_text)
from budget import create_optimizer_callback
from budget.ladder import CompactThenSummarise
from main import CALC, Answer, build_agent


def check(n, name: str, ok: bool, detail: str = "") -> None:
    print(f"{'🟩' if ok else '🟥'} {n} · {name}" + (f"\n     {detail}" if detail else ""))


def reply(content=None, calls=(), step=0):
    """A LiteLLM-shaped reply: some text, some tool calls, token usage."""
    tool_calls = [NS(id=f"s{step}c{i}", function=NS(name=n, arguments=json.dumps(a))) for i, (n, a) in enumerate(calls)]
    return NS(id=f"r{step}", model="fake",
              choices=[NS(message=NS(content=content, tool_calls=tool_calls or None),
                          finish_reason="tool_calls" if tool_calls else "stop")],
              usage=NS(prompt_tokens=100 + step, completion_tokens=7))


def scripted(*replies):
    """Swap LiteLLM for a script: each call gets the next reply. Returns a function that puts LiteLLM back."""
    script, real = list(replies), llm_module.litellm.acompletion

    async def fake(**kwargs):
        return script.pop(0)

    llm_module.litellm.acompletion = fake
    return lambda: setattr(llm_module.litellm, "acompletion", real)


def run_scripted(tracer, *replies, **agent_kwargs):
    set_tracer(tracer)
    restore = scripted(*replies)
    try:
        agent = Agent(model=LlmClient("fake"), tools=CALC, **agent_kwargs)
        return asyncio.run(agent.run("What is 12 * 34?"))
    finally:
        restore()


SCRIPT = (reply(calls=[("multiply", {"a": 12, "b": 34}), ("divide", {"a": 1, "b": 0}), ("nope", {})], step=0),
          reply("408", step=1))

# T1 · the shape: one trace; invoke_agent at the root; each LLM call and tool call a child, in order
tracer = ListTracer()
result = run_scripted(tracer, *SCRIPT)
spans = tracer.trace(result.trace_id)
root = spans[0]
children = [s.name for s in spans if s.parent_id == root.span_id]
expected = ["chat fake", "execute_tool multiply", "execute_tool divide", "execute_tool nope", "chat fake"]
shape = (root.operation == "invoke_agent" and root.parent_id is None and children == expected
         and len(tracer.spans) == len(spans) == 6 and all(s.end is not None and s.duration_ms >= 0 for s in spans))
names = (root.attributes["gen_ai.conversation.id"] == result.record.execution_id
         and spans[1].attributes["gen_ai.usage.input_tokens"] == 100
         and spans[2].attributes["gen_ai.tool.call.id"] == "s0c0")
check("T1", "a run is one trace: invoke_agent → chat, execute_tool… in order, with OTel's GenAI names",
      shape and names and result.output == "408", "\n" + tree_text(spans))

# T2 · failures: a tool that raised or didn't exist is an error span; the run itself still ends well
by_name = {s.name: s for s in spans}
divide, nope = by_name["execute_tool divide"], by_name["execute_tool nope"]
errors = (divide.status == "error" and "cannot divide by zero" in divide.status_message
          and divide.attributes["error.type"] == "_OTHER" and nope.status == "error"
          and by_name["execute_tool multiply"].status == "ok" and root.status == "ok")
check("T2", "a failed tool is an error span (status, message, error.type); the run's span stays ok",
      errors, f"divide: {divide.status} {divide.status_message!r} · nope: {nope.status} · run: {root.status}")

# T3 · record.state is working memory only: no log of any kind
check("T3", "the record carries no log: state holds working memory only",
      result.record.state == {}, f"state after a traced run: {result.record.state}")

# T4 · content only when asked: metadata always, messages, arguments and results only with capture_content
quiet = ListTracer(capture_content=False)
quiet_run = run_scripted(quiet, *SCRIPT)
attrs = [k for s in quiet.spans for k in s.attributes]
content_keys = {"gen_ai.input.messages", "gen_ai.output.messages", "gen_ai.tool.call.arguments",
                "gen_ai.tool.call.result", "gen_ai.tool.definitions", "lab.input", "lab.output"}
check("T4", "with capture_content off, no message or tool content is recorded; names, ids and counts still are",
      not content_keys & set(attrs) and "gen_ai.usage.input_tokens" in attrs and "gen_ai.tool.name" in attrs,
      f"content keys recorded: {sorted(content_keys & set(attrs)) or 'none'} · "
      f"metadata kept: {sorted({'gen_ai.usage.input_tokens', 'gen_ai.tool.name'} & set(attrs))}")


# T5 · a sink that breaks never breaks the run
class BrokenSink(Tracer):
    def on_end(self, span):
        raise RuntimeError("the collector is down")


broken = run_scripted(BrokenSink(capture_content=True), *SCRIPT)
check("T5", "a broken sink never breaks the run it watches",
      broken.output == "408", f"answer with a sink that raises on every span: {broken.output!r}")

# T6 · the budget is a span; the summariser's LLM call sits inside it; the ladder's note is on it (not in state)
tracer = set_tracer(ListTracer())
record = RunRecord()
record.add(Message(execution_id=record.execution_id, author="user", content="Who fits best?"))
for i in range(10):
    record.add(Message(execution_id=record.execution_id, author="llm", content=f"thinking {i}: " + "because " * 300))
restore = scripted(reply("Key findings: everyone is thinking.", step=9))
try:
    config.CONTEXT_WINDOW, config.BUDGET_SHARE, config.KEEP_RECENT = 2_000, 0.6, 3
    request = LlmRequest.from_record(record, ["You explore files."], [])
    asyncio.run(create_optimizer_callback(CompactThenSummarise(LlmClient("fake")))(record, request))
finally:
    restore()
budget_span = next(s for s in tracer.spans if s.operation == "budget")
inside = [s for s in tracer.spans if s.parent_id == budget_span.span_id]
note = budget_span.attributes.get("lab.budget.note") or ""
check("T6", "the budget is a span with its note; the summariser's chat is its child; state holds only the summary",
      budget_span.attributes["lab.budget.cut"] and [s.operation for s in inside] == ["chat"]
      and "summary updated" in note and set(record.state) == {"summary"},
      f"\n{tree_text(tracer.spans)}\n     state keys: {sorted(record.state)}")

# L · live: one real question through main's agent; every agent LLM call has its budget span in front.
# A plain-text run: typed runs often re-call tools until the step cap (README, Open), which is not tracing's to check.
# NIM sometimes answers 503: such a call must be an error span; every call that worked carries the provider's counts.
config.CONTEXT_WINDOW, config.BUDGET_SHARE, config.KEEP_RECENT = 1_000_000, 0.6, 5
tracer = set_tracer(ListTracer())
live = asyncio.run(build_agent().run("What is 1234 * 5678, plus 10?"))
spans = tracer.trace(live.trace_id)
top = [s for s in spans if s.parent_id == spans[0].span_id]
ops = [s.operation for s in top]
chats = [s for s in top if s.operation == "chat"]
paired = all(ops[i - 1] == "budget" for i, op in enumerate(ops) if op == "chat")
counted = all(isinstance(s.attributes.get("gen_ai.usage.input_tokens"), int) if s.status == "ok"
              else "error.type" in s.attributes for s in chats)
check("L", "live: invoke_agent → (budget, chat, tools…) per step; token counts on each call that worked, failures as errors",
      spans[0].operation == "invoke_agent" and paired and counted and "execute_tool" in ops,
      f"{len(chats)} LLM calls ({sum(s.status == 'error' for s in chats)} failed) · answer {str(live.output)[:70]!r}\n"
      + tree_text(spans))
