"""Smoke test: one streamed chat completion against build.nvidia.com.

Run from the repo root:  uv run _sandbox/nvidia/hello.py  [optional prompt]
"""
import sys

from labkit import MODEL, nvidia_client

prompt = " ".join(sys.argv[1:]) or "In two sentences, what is a KV cache and why does it matter?"
client = nvidia_client()

print(f"model: {MODEL}\n")
stream = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": prompt}],
    temperature=0.6,
    max_tokens=512,
    stream=True,
)
usage = None
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
    usage = chunk.usage or usage
print()
if usage:
    print(f"\n[tokens] prompt={usage.prompt_tokens} completion={usage.completion_tokens}")
