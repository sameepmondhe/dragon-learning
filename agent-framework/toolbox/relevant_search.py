"""The layer on top of web search: Tavily with full page text, then VectorSearch keeps only the passages relevant to
the agent's question. Each search's token report goes on its execute_tool span (agent/tracing.py)."""
import os

from tavily import TavilyClient

from agent import Message, current_span, tool
from rag.vector_search import VectorSearch

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
vector_search = VectorSearch()


def agent_question(context, fallback: str) -> str:
    """The question the agent was given: the latest user message in the run record."""
    for item in reversed(getattr(context, "items", [])):
        if isinstance(item, Message) and item.author == "user":
            return item.content
    return fallback


@tool
def search_web(context, query: str, max_results: int = 5) -> str:
    """Search the web for current information. Returns only the passages relevant to the question, with their
    sources."""
    try:
        response = tavily.search(query, max_results=max_results, include_raw_content=True)
    except Exception as e:
        return f"Error: Search failed - {e}"
    results = [r for r in response.get("results", []) if r.get("raw_content") or r.get("content")]
    if not results:
        return "No results."
    question = agent_question(context, query)
    try:
        passages, report = vector_search.run(results, question)
    except Exception as e:                            # the embedding call failed for a reason other than screening
        return f"Error: Relevance filtering failed - {e}"
    span = current_span()                             # this call's execute_tool span, if tracing is on
    if span is not None:
        span.set({"lab.search.report": str(report), "lab.search.tokens_received": report.received,
                  "lab.search.tokens_sent": report.sent, "lab.search.sources_dropped": len(report.dropped)})
        span.set_content({"lab.search.question": question})
    if not passages:
        return "Not able to find anything meaningful for this question in the search results."
    return "\n\n".join(f"[{n}] {p['title']} ({p['url']}) · similarity {p['score']:.3f}\n{p['text']}"
                       for n, p in enumerate(passages, 1))
