"""The run record: every message, tool call and tool result of one agent run, in order, under one run id."""
import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Union

from pydantic import BaseModel, Field


class Message(BaseModel):
    type: Literal["message"] = "message"
    execution_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    author: Literal["user", "llm"]
    content: str


class ToolCall(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    execution_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    author: Literal["llm"] = "llm"
    tool_call_id: str
    name: str
    arguments: dict


class ToolResult(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    execution_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    author: Literal["tool"] = "tool"
    tool_call_id: str
    name: str
    status: Literal["success", "error"] = "success"
    content: Any                                          # the tool's own value: text, a list, a model, ...


Item = Union[Message, ToolCall, ToolResult]


class StepLimitReached(Exception):
    """Raised when a run tries to take more steps than max_steps."""


class RunRecord(BaseModel):
    """One run's state. Tools receive it as `context`; `state` is a scratch pad they can read and write.
    In a session, items and state are the session's own list and dict, so the run sees every earlier
    run's items and adds its own to them; current_step and max_steps stay this run's."""

    execution_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    items: list[Item] = []
    current_step: int = 0
    max_steps: int = 25
    state: dict[str, Any] = {}
    session_id: str | None = None                         # None: a one-off run

    @classmethod
    def in_session(cls, session, max_steps: int = 25) -> "RunRecord":
        """A new run inside a session: it shares the session's items and state (the same objects, not copies)."""
        record = cls(max_steps=max_steps, session_id=session.session_id)
        record.items, record.state = session.items, session.state
        return record

    def increment_step(self) -> None:
        if self.current_step >= self.max_steps:
            raise StepLimitReached(f"run {self.execution_id} stopped at {self.max_steps} steps")
        self.current_step += 1

    async def run_tool(self, call: ToolCall, tool) -> ToolResult:
        """Run a tool with this record as its context, and add the result. A tool that raises becomes an
        error result holding the message, so the model can read it."""
        try:
            result = ToolResult(execution_id=self.execution_id, tool_call_id=call.tool_call_id, name=call.name,
                                content=await tool(self, **call.arguments))
        except Exception as e:
            result = self.error_result(call, f"{type(e).__name__}: {e}")
        self.add(result)
        return result

    def error_result(self, call: ToolCall, message: str) -> ToolResult:
        return ToolResult(execution_id=self.execution_id, tool_call_id=call.tool_call_id, name=call.name,
                          status="error", content=f"Error: {message}")

    def add(self, item: Item) -> None:
        """Append an item; it must belong to this run."""
        if item.execution_id != self.execution_id:
            raise ValueError(f"item belongs to run {item.execution_id}, not {self.execution_id}")
        self.items.append(item)

    def result_for(self, call: ToolCall) -> ToolResult | None:
        """The result recorded for a tool call, matched by tool_call_id."""
        return next((i for i in self.items
                     if isinstance(i, ToolResult) and i.tool_call_id == call.tool_call_id), None)

    def print(self) -> None:
        """Print the run as a trace, one line per item."""
        print(f"run {self.execution_id} · {self.current_step} steps (max {self.max_steps}) · state {self.state}")
        for n, i in enumerate(self.items, 1):
            body = (i.content if isinstance(i, Message)
                    else f"{i.name}({i.arguments}) [{i.tool_call_id}]" if isinstance(i, ToolCall)
                    else f"{i.name} → {i.status}: {i.content} [{i.tool_call_id}]")
            print(f"  {n:>2} {i.timestamp:%H:%M:%S.%f} {i.author:<5} {i.type:<11} {body}")
