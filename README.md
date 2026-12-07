# 🧪 dragon-learning

Hands-on reference code for LLMs and AI agents, built from scratch on the Dragon Trail. One folder per topic, each
holding the final version of its implementation (git keeps the history), with a README that says what's where, how to
run it, and what was found along the way. One Python environment (uv) serves every folder.

## Layout
```
learning/
├── agent-framework/     an AI agent framework: ReAct loop, tools (local and MCP), tracing, RAG, context budget, sessions
├── _sandbox/            small experiments
│   └── nvidia/          build.nvidia.com: hello, models, ultra_thinking
├── labkit/              shared code: nvidia_client(), MODEL
├── .env                 your keys (gitignored) · .env.example is the template
└── pyproject.toml       dependencies; add one with `uv add <package>`
```

A new topic gets its own folder at the top level. In any folder, a script needs one import:
```python
from labkit import MODEL, nvidia_client
client = nvidia_client()          # OpenAI-compatible client for build.nvidia.com
```

## Setup (once per Mac)
1. `git clone https://github.com/sameepmondhe/dragon-learning.git ~/learning && cd ~/learning`
2. `cp .env.example .env`, then paste your keys: `NVIDIA_API_KEY=nvapi-...` (and `TAVILY_API_KEY` for web search).
3. `uv sync` builds `.venv`.
4. VS Code: **File → Open Folder → `~/learning`**. `.vscode/settings.json` picks `.venv` and loads `.env`.
   Notebooks: pick the kernel `.venv (Python 3.13)`.

## Sandbox
```bash
uv run _sandbox/nvidia/hello.py "explain LoRA"   # streamed chat with NVIDIA_MODEL
uv run _sandbox/nvidia/models.py nemotron        # list catalog models (some listed ones 404 or hang)
uv run _sandbox/nvidia/ultra_thinking.py         # Nemotron 3 Ultra: thinking streamed, then the answer
```
The default model is `nvidia/nemotron-3-ultra-550b-a55b`; change `NVIDIA_MODEL` in `.env` to try another.
