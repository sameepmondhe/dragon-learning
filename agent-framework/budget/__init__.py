"""A context budget for each LLM call: the record stays whole, and only the request is cut, by a
token count, in order of cost: nothing under the budget; over it, compaction; still over, summarisation.

    make_budget(llm_client)   the agent's default: compact → summarise, at config's budget
    SLIDING_WINDOW            the simpler cut: the latest question + the last N items
"""
from .compaction import apply_compaction
from .ladder import CompactThenSummarise
from .optimizer import create_optimizer_callback
from .strategies import apply_sliding_window
from .summarisation import apply_summarisation
from .tokens import count_tokens

SLIDING_WINDOW = create_optimizer_callback(apply_sliding_window)


def make_budget(llm_client):
    return create_optimizer_callback(CompactThenSummarise(llm_client))
