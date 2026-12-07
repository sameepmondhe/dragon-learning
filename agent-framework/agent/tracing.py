"""Tracing: a run as a tree of spans, apart from the run's record (Po's call, 2026-12-01, the architecture walkthrough).

Watching a run is not part of the run. The record keeps the history and the run's working memory (state); a span says
what happened, when, for how long and inside what, and goes to a sink the program chooses. Callbacks stay for
changing a step; spans are for watching it.

    with get_tracer().span("execute_tool add", {"gen_ai.tool.name": "add"}) as span:
        ...
        span.set({"lab.tool.status": "success"})

The shape is OpenTelemetry's: a span has a start, an end, a status and a parent; the spans of one question share a
trace_id. Attribute names are OTel's GenAI ones (gen_ai.*, status Development) where one exists, and carry a lab.*
prefix where we made one up. As in OTel, there is one tracer for the process (set_tracer), and the current span rides
in a context variable, so a span opened inside another becomes its child without being passed around. Message
content (prompts, replies, tool arguments and results) can hold personal data: it is recorded only when the tracer's
capture_content is on.
"""
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone

OTHER_ERROR = "_OTHER"                    # OTel's error.type when there is no better name for the failure


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Span:
    """One timed piece of work: a run, an LLM call, a tool call, a budget check."""
    name: str                             # e.g. "chat nvidia_nim/…", "execute_tool add", "budget"
    trace_id: str                         # shared by every span of one question (one run() call)
    span_id: str
    parent_id: str | None                 # the span this one ran inside; None for the root
    capture_content: bool                 # copied from the tracer: may set_content record anything?
    attributes: dict = field(default_factory=dict)
    start: datetime = field(default_factory=_now)
    end: datetime | None = None
    status: str = "ok"                    # "ok" or "error"
    status_message: str = ""              # what went wrong, when status is "error"

    def set(self, attributes: dict) -> None:
        """Metadata: names, ids, counts, durations. Always recorded."""
        self.attributes.update(attributes)

    def set_content(self, attributes: dict) -> None:
        """Content: messages, arguments, results. Recorded only when capture_content is on."""
        if self.capture_content:
            self.attributes.update(attributes)

    def fail(self, message: str, error_type: str = OTHER_ERROR) -> None:
        self.status, self.status_message = "error", message
        self.attributes["error.type"] = error_type

    @property
    def operation(self) -> str:
        """What kind of span: OTel's gen_ai.operation.name (chat, execute_tool, invoke_agent), else its name."""
        return self.attributes.get("gen_ai.operation.name", self.name)

    @property
    def duration_ms(self) -> float | None:
        return None if self.end is None else (self.end - self.start).total_seconds() * 1000

    def to_dict(self) -> dict:
        return {"name": self.name, "operation": self.operation, "trace_id": self.trace_id, "span_id": self.span_id,
                "parent_id": self.parent_id, "start": self.start.isoformat(timespec="milliseconds"),
                "duration_ms": self.duration_ms, "status": self.status, "status_message": self.status_message,
                "attributes": self.attributes}


_current: ContextVar[Span | None] = ContextVar("current_span", default=None)


class Tracer:
    """Opens spans. Where a finished span goes is a subclass's choice (on_end); this one keeps nothing, so with it
    tracing is off. Content is off by default: a sink that needs it (the lab's page) turns it on."""

    def __init__(self, capture_content: bool = False):
        self.capture_content = capture_content

    @contextmanager
    def span(self, name: str, attributes: dict | None = None):
        parent = _current.get()
        span = Span(name=name, trace_id=parent.trace_id if parent else uuid.uuid4().hex,
                    span_id=uuid.uuid4().hex[:16], parent_id=parent.span_id if parent else None,
                    capture_content=self.capture_content, attributes=dict(attributes or {}))
        token = _current.set(span)                    # spans opened inside this block become its children
        try:
            yield span
        except BaseException as e:                    # the block raised: the span records it, the error goes on
            span.fail(f"{type(e).__name__}: {e}", type(e).__name__)
            raise
        finally:
            span.end = _now()
            _current.reset(token)
            try:
                self.on_end(span)
            except Exception:                         # a broken sink must never break the run it watches
                pass

    def on_end(self, span: Span) -> None:
        """Called once per span, when it ends (children end before their parent)."""


class ListTracer(Tracer):
    """Keeps finished spans in memory: for the web page, the checks and the terminal. A production sink would queue
    them and send them in batches, in the background, to a collector instead."""

    def __init__(self, capture_content: bool = True):
        super().__init__(capture_content)
        self.spans: list[Span] = []

    def on_end(self, span: Span) -> None:
        self.spans.append(span)

    def trace(self, trace_id: str) -> list[Span]:
        """One question's spans, in the order they started."""
        return sorted((s for s in self.spans if s.trace_id == trace_id), key=lambda s: s.start)

    def take(self, trace_id: str) -> list[Span]:
        """trace(), and forget those spans, so a long-running server doesn't keep every question forever."""
        spans = self.trace(trace_id)
        self.spans = [s for s in self.spans if s.trace_id != trace_id]
        return spans

    def clear(self) -> None:
        self.spans = []


_tracer: Tracer = Tracer()


def get_tracer() -> Tracer:
    """The process's tracer (tracing off until set_tracer is called)."""
    return _tracer


def set_tracer(tracer: Tracer) -> Tracer:
    global _tracer
    _tracer = tracer
    return tracer


def current_span() -> Span | None:
    """The span open where this is called, e.g. a tool's execute_tool span, so a tool can add what it knows."""
    return _current.get()


def tree_text(spans: list[Span]) -> str:
    """Spans as an indented tree, one line each: name · duration · status · a few counts."""
    children: dict = {}
    for s in spans:
        children.setdefault(s.parent_id, []).append(s)
    ids = {s.span_id for s in spans}
    lines = []

    def walk(span: Span, depth: int) -> None:
        a = span.attributes
        facts = [f"{a[k]:,} {label}" for k, label in (("gen_ai.usage.input_tokens", "in"),
                                                     ("gen_ai.usage.output_tokens", "out"),
                                                     ("lab.budget.tokens", "tokens")) if isinstance(a.get(k), int)]
        if a.get("lab.budget.note"):
            facts.append(a["lab.budget.note"])
        status = "" if span.status == "ok" else f" ✗ {span.status_message[:80]}"
        lines.append(f"{'  ' * depth}{span.name} · {span.duration_ms or 0:,.0f} ms"
                     + (f" · {' · '.join(facts)}" if facts else "") + status)
        for child in children.get(span.span_id, []):
            walk(child, depth + 1)

    for root in (s for s in spans if s.parent_id not in ids):
        walk(root, 0)
    return "\n".join(lines)
