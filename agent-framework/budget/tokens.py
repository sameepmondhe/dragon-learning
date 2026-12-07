"""count_tokens: what one LLM call sends, in tokens: instructions, contents and tool definitions.

The request is first converted to the API's message format, so what's counted is what gets sent. tiktoken is exact
for OpenAI's models and an estimate for everything else, the lab's NIM model included."""
import json

import tiktoken

from agent.llm import LlmClient, LlmRequest

PER_MESSAGE = 4                                   # overhead per message: role, separators


def _encoding(model_id: str | None):
    try:
        return tiktoken.encoding_for_model(model_id or "gpt-5")
    except KeyError:                              # a model tiktoken doesn't know
        return tiktoken.get_encoding("o200k_base")


def count_tokens(request: LlmRequest, model_id: str | None = None) -> int:
    enc = _encoding(model_id)

    def n(text: str) -> int:
        return len(enc.encode(text, disallowed_special=()))

    total = 0
    for message in LlmClient._build_messages(request):
        total += PER_MESSAGE + n(message.get("content") or "")
        for call in message.get("tool_calls", []):
            total += n(call["function"]["name"]) + n(call["function"]["arguments"])
    for tool in request.tools:
        total += n(json.dumps(tool.tool_definition))
    return total
