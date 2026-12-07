"""The ladder: cut in order of cost. The optimizer callback only calls it once a request is over
budget, so "do nothing" is rung 0 and lives there; this runs rung 1, counts again, and runs rung 2 only if still over.
It returns what it did, as a note the optimizer puts on its budget span."""
import config

from .compaction import apply_compaction
from .summarisation import apply_summarisation
from .tokens import count_tokens


class CompactThenSummarise:
    __name__ = "compact → summarise"

    def __init__(self, llm_client, keep_recent: int | None = None):
        self.llm_client = llm_client                    # Po: the agent's own model, for now
        self.keep_recent = keep_recent

    async def __call__(self, context, request) -> str:
        raw = list(request.contents)                    # before compaction: what the summariser reads (Po's revision)
        apply_compaction(context, request, self.keep_recent)
        after = count_tokens(request)
        if after <= config.token_budget():
            return f"compaction enough ({after:,} tokens)"
        outcome = await apply_summarisation(context, request, self.llm_client, self.keep_recent, raw=raw)
        return f"compaction left {after:,} tokens → summary " + {
            "updated": "updated (1 LLM call)", "reused": "reused (no LLM call)",
            "failed": "FAILED (1 LLM call): bookmark kept, compacted request sent", "skipped": "skipped"}[outcome]
