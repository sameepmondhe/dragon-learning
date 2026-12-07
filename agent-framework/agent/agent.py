"""A ReAct agent: ask the model, run the tools it calls, feed the results back (errors included), until it answers
or max_steps runs out. With an output_type, the answer is a validated object handed in through a final_answer tool.

Callbacks: functions called at fixed points, (context, x) → None to carry on, or a value:
    before_llm(context, request)   a value is used as the reply, and the LLM isn't called
    after_llm(context, reply)      a value replaces the reply
    before_tool(context, call)     a value is used as the tool's result, and the tool doesn't run
    after_tool(context, result)    a ToolResult replaces the result
At each point the first callback that returns a value wins, and the rest don't run (Early Exit). Sync or async.

Tracing (agent/tracing.py, Po's call 2026-12-01): callbacks change a step; spans watch it. Each run() is an
invoke_agent span, each tool call an execute_tool span inside it, and the LLM client adds a chat span per call.

Sessions: run(question, session_id=…) loads the session before the run and updates it after, through
the agent's session manager (in memory unless one is given). No session_id: a one-off run, nothing kept."""
import inspect
import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from .llm import LlmClient, LlmRequest, as_text
from .record import Message, RunRecord, StepLimitReached, ToolCall, ToolResult
from .session import BaseSessionManager, InMemorySessionManager
from .tools import Tool, load_mcp_tools, tool
from .tracing import current_span, get_tracer

FINAL_ANSWER = "final_answer"
FINISH_INSTRUCTION = (f"You must finish by calling {FINAL_ANSWER}. As soon as the results you already have answer the "
                      f"question, call {FINAL_ANSWER} with the answer. Do not repeat a tool call you have already made.")


@dataclass
class AgentResult:
    output: Any                 # the answer: text, an output_type object, or None if max_steps ran out
    record: RunRecord           # every step of the run (in a session: the whole conversation so far)
    trace_id: str = ""          # this run's spans, in the tracer (get_tracer())
    session_id: str | None = None   # the session the run belongs to; None for a one-off run


class Agent:
    """Local tools are used as given; MCP servers' tools are loaded on the first run."""

    def __init__(self, model: LlmClient, tools: list[Tool] | None = None, mcp_servers: list[dict] | None = None,
                 instructions: str = "", max_steps: int = 10, name: str = "agent",
                 output_type: type[BaseModel] | None = None,
                 before_llm_callbacks: list | None = None, after_llm_callbacks: list | None = None,
                 before_tool_callbacks: list | None = None, after_tool_callbacks: list | None = None,
                 session_manager: BaseSessionManager | None = None):
        self.model = model
        self.local_tools = list(tools or [])
        self.mcp_servers = list(mcp_servers or [])
        self.instructions = instructions
        self.max_steps = max_steps
        self.name = name
        self.output_type = output_type
        self.tools: list[Tool] | None = None
        self.before_llm_callbacks = list(before_llm_callbacks or [])
        self.after_llm_callbacks = list(after_llm_callbacks or [])
        self.before_tool_callbacks = list(before_tool_callbacks or [])
        self.after_tool_callbacks = list(after_tool_callbacks or [])
        self.session_manager = session_manager or InMemorySessionManager()

    @staticmethod
    async def _first_answer(callbacks: list, context, value):
        """Call each callback in turn; the first one that returns something other than None decides."""
        for callback in callbacks:
            answer = callback(context, value)
            if inspect.isawaitable(answer):          # an async callback: wait for its value
                answer = await answer
            if answer is not None:
                return answer                        # Early Exit: the rest don't run
        return None

    async def _setup_tools(self) -> None:
        """Combine local and MCP tools, plus final_answer when an output_type is set; names must be unique."""
        tools = list(self.local_tools)
        for connection in self.mcp_servers:
            tools += await load_mcp_tools(connection)
        if self.output_type is not None:
            tools.append(self._final_answer_tool())
        names = [t.name for t in tools]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"two tools share a name: {dupes}")
        self.tools = tools

    def _final_answer_tool(self) -> Tool:
        output_type = self.output_type

        def final_answer(output: output_type) -> output_type:     # validated on the way in by Tool
            return output

        return tool(final_answer, name=FINAL_ANSWER,
                    description="Return the final answer, matching the required schema. Call this to finish.")

    async def run(self, question: str, record: RunRecord | None = None, session_id: str | None = None) -> AgentResult:
        """Answer a question. With a session_id, the run belongs to that session: loaded (or created) before,
        updated after. Without one, a one-off run; passing your own record still continues it, in this process."""
        if record is not None and session_id is not None:
            raise ValueError("pass a record or a session_id, not both")
        session = await self.session_manager.get_or_create(session_id) if session_id is not None else None  # load
        if session is not None:
            record = RunRecord.in_session(session, max_steps=self.max_steps)
        elif record is None:
            record = RunRecord(max_steps=self.max_steps)
        start = record.current_step
        with get_tracer().span(f"invoke_agent {self.name}", {
                "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": self.name,
                "gen_ai.conversation.id": session_id or record.execution_id}) as span:
            span.set_content({"lab.input": question})
            if self.tools is None:
                await self._setup_tools()
            output = await self._loop(question, record)
            span.set({"lab.steps": record.current_step - start, "lab.answered": output is not None})
            span.set_content({"lab.output": output.model_dump(mode="json") if hasattr(output, "model_dump")
                              else output})
            if session is not None:
                await self.session_manager.update(session)                                  # save
            return AgentResult(output=output, record=record, trace_id=span.trace_id, session_id=session_id)

    async def _loop(self, question: str, record: RunRecord):
        """Think, act, repeat: the output, or None when max_steps runs out."""
        record.add(Message(execution_id=record.execution_id, author="user", content=question))
        start = record.current_step
        while record.current_step - start < self.max_steps:                     # max_steps per call
            request = self._prepare_request(record)
            reply = await self._first_answer(self.before_llm_callbacks, record, request)
            if reply is None:                                                    # nobody answered: ask the LLM
                reply = await self.model.generate(request)
            replacement = await self._first_answer(self.after_llm_callbacks, record, reply)
            if replacement is not None:
                reply = replacement
            items, bad_arguments = self._parse(reply, record.execution_id)
            for item in items:                        # the whole reply first: text, then every call
                record.add(item)
            calls = [i for i in items if isinstance(i, ToolCall)]
            results = await self._act(record, calls, bad_arguments)
            try:
                record.increment_step()
            except StepLimitReached:                  # the record's own cap (a whole conversation)
                return None
            done, output = self._final(items, results)
            if done:
                return output
        return None                                                              # max_steps ran out

    def _prepare_request(self, record: RunRecord) -> LlmRequest:
        if self.output_type is not None:
            tool_choice = "required"                  # the model must answer through final_answer
        else:
            tool_choice = "auto" if self.tools else None
        instructions = [self.instructions] if self.instructions else []
        if self.output_type is not None:
            instructions.append(FINISH_INSTRUCTION)  # the agent's own fragment: how a typed run ends
        return LlmRequest.from_record(record, instructions, self.tools, tool_choice=tool_choice)

    async def _act(self, record: RunRecord, calls: list[ToolCall], bad_arguments: dict[str, str]) -> list:
        """Run each call, each in its execute_tool span. An unknown tool, bad arguments or a raising tool becomes an
        error result."""
        by_name = {t.name: t for t in self.tools}
        results = []
        for call in calls:
            with get_tracer().span(f"execute_tool {call.name}", {
                    "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": call.name,
                    "gen_ai.tool.call.id": call.tool_call_id, "gen_ai.tool.type": "function"}) as span:
                span.set_content({"gen_ai.tool.call.arguments": call.arguments})
                if call.tool_call_id in bad_arguments:
                    result = record.error_result(call, f"arguments were not valid JSON: {bad_arguments[call.tool_call_id]}")
                    record.add(result)
                elif call.name not in by_name:
                    result = record.error_result(call, f"no tool named '{call.name}'. Available: {sorted(by_name)}")
                    record.add(result)
                else:
                    result = await self._run_with_callbacks(record, call, by_name[call.name])
                text = as_text(result.content)
                span.set({"lab.tool.status": result.status, "lab.tool.chars": len(text)})
                span.set_content({"gen_ai.tool.call.result": text})
                if result.status == "error":
                    span.fail(text)
            results.append(result)
        return results

    async def _run_with_callbacks(self, record: RunRecord, call: ToolCall, tool: Tool) -> ToolResult:
        """Three stages: before callbacks (a value skips the tool), the tool, after callbacks (a value replaces)."""
        answer = await self._first_answer(self.before_tool_callbacks, record, call)          # 1 before
        if answer is None:
            result = await record.run_tool(call, tool)                                       # 2 the tool
        else:                                                                                # answered in its place
            result = ToolResult(execution_id=record.execution_id, tool_call_id=call.tool_call_id, name=call.name,
                                content=answer)
            record.add(result)
            _mark("lab.tool.answered_by_callback")
        replacement = await self._first_answer(self.after_tool_callbacks, record, result)    # 3 after
        if replacement is not None:
            _mark("lab.tool.replaced_by_callback")
            record.items[next(i for i, item in enumerate(record.items) if item is result)] = replacement
            result = replacement
        return result

    def _final(self, items: list, results: list[ToolResult]) -> tuple[bool, Any]:
        """Is the run over, and with what output?"""
        if self.output_type is not None:              # only a successful final_answer ends it
            for r in results:
                if r.name == FINAL_ANSWER and r.status == "success":
                    return True, r.content
            return False, None
        if any(isinstance(i, ToolCall) for i in items):
            return False, None                        # tools ran: the model reads the results next step
        return True, next((i.content for i in items if isinstance(i, Message)), None)

    @staticmethod
    def _parse(reply, execution_id: str) -> tuple[list, dict[str, str]]:
        """A model reply → record items (its text as a Message, each tool call as a ToolCall), plus the calls
        whose arguments weren't valid JSON."""
        if isinstance(reply, Message):                # a failed call, or a callback's answer: stamped with THIS run,
            return [reply.model_copy(update={"execution_id": execution_id})], {}   # whoever built it (a session's
                                                      # first item belongs to an earlier run)
        msg = reply.choices[0].message
        items, bad = [], {}
        if msg.content:
            items.append(Message(execution_id=execution_id, author="llm", content=msg.content))
        for tc in msg.tool_calls or []:
            try:
                arguments = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as e:
                arguments, bad[tc.id] = {}, f"{e}"
            items.append(ToolCall(execution_id=execution_id, tool_call_id=tc.id, name=tc.function.name,
                                  arguments=arguments))
        return items, bad


def _mark(attribute: str) -> None:
    """Note on the open span (the tool's) that a callback stepped in."""
    span = current_span()
    if span is not None:
        span.set({attribute: True})
