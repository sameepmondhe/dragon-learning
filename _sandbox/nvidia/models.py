"""List the models the NVIDIA API catalog serves. Run from the repo root:  uv run _sandbox/nvidia/models.py [filter]"""
import sys

from labkit import nvidia_client

needle = sys.argv[1].lower() if len(sys.argv) > 1 else ""
for m in sorted(nvidia_client().models.list(), key=lambda m: m.id):
    if needle in m.id.lower():
        print(m.id)
