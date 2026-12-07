"""Po's agent framework, built from scratch: one entry point for everything.

Usage (from this folder):
    python main.py "What is 1234 * 5678?"            one question → a typed answer, its spans, each search's token report
    python main.py                                    chat in the browser: every LLM call and tool call, as spans
    python main.py --explore hiring.zip "question"    explore an attachment from data/attachments/; the record + spans
    --mcp                                             take web search from the MCP server instead of the local tool
"""
import asyncio
import os
import sys
from pathlib import Path

import labkit  # loads the root .env before any tool reads it

from pydantic import BaseModel

from agent import Agent, ListTracer, LlmClient, RunRecord, set_tracer, tree_text
from budget import make_budget
from toolbox import calc
from toolbox.files import TOOLS as FILE_TOOLS, close_workspace, open_workspace
from toolbox.relevant_search import search_web

HERE = Path(__file__).resolve().parent
INSTRUCTIONS = "You are a helpful assistant. Use tools when needed."
EXPLORE_INSTRUCTIONS = "You are a helpful assistant that can explore files to answer questions."
EXPLORE_STEPS = 20                                    # exploring files is many small steps
CALC = [calc.add, calc.subtract, calc.multiply, calc.divide]


class Answer(BaseModel):
    answer: str                 # the answer itself
    sources: list[str]          # URLs the agent relied on, if it searched
    tools_used: list[str]       # tool names, in the order used


def model() -> LlmClient:
    return LlmClient(model=f"nvidia_nim/{labkit.MODEL}", api_key=os.getenv("NVIDIA_API_KEY"),
                     api_base=os.getenv("NVIDIA_BASE_URL"))


def server(name: str) -> dict:
    """Start servers/<name> over stdio, as a module from this folder."""
    return {"command": sys.executable, "args": ["-m", f"servers.{name}"], "cwd": str(HERE)}


def build_agent(tools: list | None = None, mcp: bool = False, budget=True, instructions: str = INSTRUCTIONS,
                **kwargs) -> Agent:
    """The calculator plus web search (local, filtered to the relevant passages; or over MCP), with the context
    budget (config.py) in front of every LLM call. Pass tools to replace that set. Watching it is tracing's job
    (set_tracer), not the agent's: nothing here changes when a tracer is set.
    budget: True → compact, then summarise with the agent's own model · a callback → that one · False → none."""
    if tools is None:
        tools = CALC if mcp else CALC + [search_web]
    llm = model()
    hooks = {"before_llm_callbacks": [make_budget(llm) if budget is True else budget]} if budget else {}
    return Agent(model=llm, tools=tools, mcp_servers=[server("search_server")] if mcp else [],
                 instructions=instructions, **hooks, **kwargs)


async def explore(zip_name: str, question: str, user: str = "default", budget=True):
    """One problem: a fresh workspace with only its attachment, the file tools, the trace; deleted at the end."""
    ws = open_workspace(zip_name, user)
    try:
        agent = build_agent(tools=FILE_TOOLS, instructions=EXPLORE_INSTRUCTIONS, max_steps=EXPLORE_STEPS, budget=budget)
        record = RunRecord(max_steps=EXPLORE_STEPS, state={"workspace": str(ws)})
        return await agent.run(f"{question}\n\nThe attached file is located at: {ws / zip_name}", record=record)
    finally:
        close_workspace(ws)


async def main(args: list[str]):
    mcp = "--mcp" in args
    args = [a for a in args if a != "--mcp"]
    if args[:1] == ["--explore"]:
        from data.make_sample import QUESTION
        tracer = set_tracer(ListTracer())
        result = await explore(args[1] if len(args) > 1 else "hiring.zip", " ".join(args[2:]) or QUESTION)
        result.record.print()
        print("\nSPANS\n" + tree_text(tracer.trace(result.trace_id)))
        print("\nANSWER\n", result.output)
    elif args and args != ["--web"]:
        tracer = set_tracer(ListTracer())
        result = await build_agent(mcp=mcp, output_type=Answer).run(" ".join(args))
        print(result.output.model_dump_json(indent=2) if result.output is not None else None)
        spans = tracer.trace(result.trace_id)
        print("\n" + tree_text(spans))
        for s in spans:
            if "lab.search.report" in s.attributes:
                print(f"search {s.attributes['gen_ai.tool.call.arguments']['query']!r}: {s.attributes['lab.search.report']}")
    else:                                             # no question: the chat, in the browser (the terminal chat is gone)
        from web.server import serve
        await serve(build_agent(mcp=mcp, output_type=Answer))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
