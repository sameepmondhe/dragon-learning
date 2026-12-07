"""Nemotron 3 Ultra with thinking on: streams the reasoning, then the answer.

Run from the repo root:  uv run _sandbox/nvidia/ultra_thinking.py  [optional prompt]
"""
import sys

from labkit import nvidia_client

prompt = " ".join(sys.argv[1:]) or "Write a limerick about the wonders of GPU computing."
client = nvidia_client()

completion = client.chat.completions.create(
    model="nvidia/nemotron-3-ultra-550b-a55b",
    messages=[{"role": "user", "content": prompt}],
    temperature=1,
    top_p=0.95,
    max_tokens=16384,
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    stream=True,
)

print("--- thinking ---")
answering = False
for chunk in completion:
    if not chunk.choices:
        continue
    reasoning = getattr(chunk.choices[0].delta, "reasoning_content", None)
    if reasoning:
        print(reasoning, end="", flush=True)
    if chunk.choices[0].delta.content:
        if not answering:
            print("\n\n--- answer ---")
            answering = True
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
