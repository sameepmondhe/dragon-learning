"""The agent's settings, in one place (Po's spec 2026-11-30). The budget callback reads them at every
LLM call, so a change (here, in the root .env, or `config.X = ...` at runtime) applies from the next call, with no change to
the agent loop."""
import os

import labkit  # noqa: F401  loads the root .env first, so its values override the defaults below

CONTEXT_WINDOW = int(os.getenv("CONTEXT_WINDOW", 1_000_000))       # the model's window in tokens (Po: assume 1M)
BUDGET_SHARE = float(os.getenv("CONTEXT_BUDGET_SHARE", 0.6))        # cut once a request passes this share of it;
                                                                    # the rest is room for the reply (sliding window: 0.5;
                                                                    # compact → summarise, Po: 60%)
WINDOW_ITEMS = int(os.getenv("WINDOW_ITEMS", 20))                   # the sliding window: the question + this many
                                                                    # items (a message, tool call or tool result each)
KEEP_RECENT = int(os.getenv("KEEP_RECENT", 5))                      # compaction and summarisation leave the last
                                                                    # this many items raw (a call and its result
                                                                    # are never split, so it can be a few more)


def token_budget() -> int:
    """The token count above which a request gets cut."""
    return int(CONTEXT_WINDOW * BUDGET_SHARE)
