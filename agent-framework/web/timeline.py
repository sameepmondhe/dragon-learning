"""One question's spans, ready for JSON. The spans already hold everything the page shows, in the order it happened
and nested as it ran (agent/tracing.py), so there's nothing left to stitch together: this only makes values
JSON-friendly, turning JSON-looking text (a tool's result, a call's arguments) back into data the page draws as a tree."""
import ast
import json


def to_json(value):
    """Any value as something json.dumps can take: models dumped, JSON-looking text parsed."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, str):
        return _parse(value)
    if isinstance(value, dict):
        return {k: to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    return value


def _parse(text: str):
    """JSON text, a Python literal, or a stream of JSON objects (one per MCP content block) → data; else the text."""
    for parse in (json.loads, ast.literal_eval):
        try:
            value = parse(text)
        except Exception:
            continue
        if isinstance(value, (dict, list)):
            return value
    decoder, values, i = json.JSONDecoder(), [], 0
    try:
        while i < len(text):
            while i < len(text) and text[i].isspace():
                i += 1
            if i == len(text):
                break
            value, i = decoder.raw_decode(text, i)
            values.append(value)
    except ValueError:
        return text
    return values if len(values) > 1 else text


def span_json(span) -> dict:
    """A span as the page reads it: its fields, with its attributes made JSON-friendly."""
    data = span.to_dict()
    data["attributes"] = to_json(data["attributes"])
    return data
