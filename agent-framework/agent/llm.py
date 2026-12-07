"""The LLM layer. LlmRequest holds what one call sends; LlmClient translates it into a provider's messages and calls
the model through LiteLLM, so switching provider means changing the model string. Every call is a `chat` span
(agent/tracing.py), opened here in the client, so any caller's calls are traced: the agent's and the summariser's."""
import asyncio
import json
from dataclasses import dataclass, field

import litellm

from .record import Item, Message, RunRecord, ToolCall, ToolResult
from .tools import Tool
from .tracing import get_tracer

# failures worth another try: the provider busy or briefly unreachable (NIM answers 503 to about 1 call in 3 on a bad
# day, 2026-12-01). Anything else (a bad key, a bad request) fails at once.
RETRYABLE = (litellm.ServiceUnavailableError, litellm.RateLimitError, litellm.APIConnectionError, litellm.Timeout,
             litellm.InternalServerError)


@dataclass
class LlmRequest:
    """Everything one LLM call needs. Built from a run record; `select` decides which items the model sees."""

    instructions: list[str] = field(default_factory=list)
    contents: list[Item] = field(default_factory=list)
    tools: list[Tool] = field(default_factory=list)
    tool_choice: str | None = None
    record_items: int = 0       # how many record items existed when it was built; a cut to contents leaves it alone

    @classmethod
    def from_record(cls, record: RunRecord, instructions: list[str], tools: list[Tool],
                    tool_choice: str | None = None) -> "LlmRequest":
        return cls(instructions=instructions, contents=cls.select(record), tools=tools, tool_choice=tool_choice,
                   record_items=len(record.items))

    @staticmethod
    def select(record: RunRecord) -> list[Item]:
        """The items sent to the model. Currently every item; override to trim, summarise or filter."""
        return list(record.items)


class LlmClient:
    """Sends an LlmRequest to a model. Extra config (temperature, api_base, ...) goes with every call. A busy or
    unreachable provider is tried again, up to `retries` more times, waiting 2 s, 4 s, 8 s…"""

    def __init__(self, model: str, retries: int = 3, **config):
        self.model = model
        self.retries = retries
        self.config = config

    async def generate(self, request: LlmRequest):
        messages = self._build_messages(request)
        kwargs = dict(model=self.model, messages=messages, **self.config)
        if request.tools:
            kwargs["tools"] = [t.tool_definition for t in request.tools]
        if request.tool_choice:
            kwargs["tool_choice"] = request.tool_choice
        with get_tracer().span(f"chat {self.model}", {
                "gen_ai.operation.name": "chat", "gen_ai.request.model": self.model,
                "lab.request.tool_choice": request.tool_choice, "lab.request.tools": [t.name for t in request.tools],
                "lab.request.items": len(request.contents),           # items sent (after any budget cut)
                "lab.request.record_items": request.record_items}) as span:   # items in the record then
            span.set_content({"gen_ai.input.messages": messages, "gen_ai.tool.definitions": kwargs.get("tools", [])})
            for attempt in range(self.retries + 1):
                try:
                    reply = await litellm.acompletion(**kwargs)
                    break
                except Exception as e:                    # a failed call is returned, never raised
                    if isinstance(e, RETRYABLE) and attempt < self.retries:
                        span.set({"lab.retries": attempt + 1, "lab.last_retry_error": type(e).__name__})
                        await asyncio.sleep(2 ** (attempt + 1))
                        continue
                    span.fail(f"{type(e).__name__}: {e}", type(e).__name__)
                    return Message(execution_id=request.contents[0].execution_id if request.contents else "",
                                   author="llm", content=f"Error: {type(e).__name__}: {e}")
            metadata, content = reply_attributes(reply)
            span.set(metadata)
            span.set_content(content)
            return reply

    @staticmethod
    def _build_messages(request: LlmRequest) -> list[dict]:
        """Record items → provider messages. One reply's tool calls share one assistant message."""
        messages = [{"role": "system", "content": text} for text in request.instructions]
        for item in request.contents:
            if isinstance(item, Message):
                messages.append({"role": "user" if item.author == "user" else "assistant", "content": item.content})
            elif isinstance(item, ToolCall):
                call = {"id": item.tool_call_id, "type": "function",
                        "function": {"name": item.name, "arguments": json.dumps(item.arguments)}}
                last = messages[-1] if messages else None
                if last and last["role"] == "assistant":           # same reply: join its assistant message
                    last.setdefault("tool_calls", []).append(call)
                else:                                              # no assistant message in front: start one
                    messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
            elif isinstance(item, ToolResult):
                messages.append({"role": "tool", "tool_call_id": item.tool_call_id, "content": as_text(item.content)})
        return messages


def reply_attributes(reply) -> tuple[dict, dict]:
    """A raw reply → (metadata, content) span attributes: ids, finish reason, tokens; then what the model said."""
    choice = reply.choices[0]
    msg = choice.message
    calls = msg.tool_calls or []
    metadata = {"gen_ai.response.id": getattr(reply, "id", None), "gen_ai.response.model": getattr(reply, "model", None),
                "gen_ai.response.finish_reasons": [getattr(choice, "finish_reason", None)],
                "lab.response.tool_calls": [tc.function.name for tc in calls]}
    usage = getattr(reply, "usage", None)
    if usage:
        metadata["gen_ai.usage.input_tokens"] = usage.prompt_tokens
        metadata["gen_ai.usage.output_tokens"] = usage.completion_tokens
    content = {"gen_ai.output.messages": [{"role": "assistant", "content": msg.content, "tool_calls": [
        {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments} for tc in calls]}]}
    reasoning = getattr(msg, "reasoning_content", None)
    if reasoning:
        content["lab.response.reasoning"] = reasoning
    return metadata, content


def as_text(value) -> str:
    """A tool's value as the text the model reads: strings as they are, everything else as JSON."""
    if isinstance(value, str):
        return value
    if hasattr(value, "model_dump_json"):
        return value.model_dump_json()
    return json.dumps(value, default=str, ensure_ascii=False)
