"""labkit: shared setup for every lab script. Loads the root .env and returns an OpenAI-compatible client for NVIDIA's API catalog."""
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

LAB = Path(__file__).resolve().parent.parent
load_dotenv(LAB / ".env")

MODEL = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")


def nvidia_client() -> OpenAI:
    key = os.getenv("NVIDIA_API_KEY", "")
    if not key.startswith("nvapi-") or "REPLACE_ME" in key:
        raise SystemExit("Put your real key in the root .env (NVIDIA_API_KEY=nvapi-...).")
    return OpenAI(
        base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        api_key=key,
    )
