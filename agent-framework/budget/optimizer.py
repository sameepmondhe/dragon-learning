"""create_optimizer_callback: a before_llm callback that measures each request and cuts it only when it's over budget.

The cutting technique is a parameter, so a new one (compaction, summarisation) plugs in without touching this file or
the agent loop. Every check is a `budget` span (agent/tracing.py): the count, the limit and, when it cut, what was
sent and the strategy's own note. A strategy that calls an LLM (the summariser) shows up as a chat span inside it."""
import inspect
from typing import Awaitable, Callable

import config
from agent import get_tracer

from .tokens import count_tokens

Strategy = Callable[..., None | str | Awaitable[None | str]]   # (context, request) -> an optional note; sync or async


def create_optimizer_callback(apply_optimization: Strategy, threshold: int | None = None):
    """threshold None → config.token_budget(), read at every call. The callback always returns None: the LLM call
    goes ahead, with the request cut or as it was."""
    name = getattr(apply_optimization, "__name__", type(apply_optimization).__name__)

    async def optimizer(context, request):
        limit = config.token_budget() if threshold is None else threshold
        tokens, items = count_tokens(request), len(request.contents)
        with get_tracer().span("budget", {"lab.budget.tokens": tokens, "lab.budget.limit": limit,
                                          "lab.budget.items": items, "lab.budget.cut": tokens > limit}) as span:
            if tokens <= limit:
                return None
            note = apply_optimization(context, request)
            if inspect.isawaitable(note):
                note = await note
            span.set({"lab.budget.strategy": name, "lab.budget.items_sent": len(request.contents),
                      "lab.budget.tokens_sent": count_tokens(request),
                      "lab.budget.note": note if isinstance(note, str) else None})   # the strategy's own account
        return None

    return optimizer
