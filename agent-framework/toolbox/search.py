"""Web search tool, using Tavily. Reads TAVILY_API_KEY from the environment."""
import os
import time

from tavily import TavilyClient
from tavily.errors import UsageLimitExceededError

from agent import tool

ATTEMPTS = 3                                          # tries on a rate limit
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def search_web(query: str, max_results: int = 3, topic: str = "general",
               time_range: str | None = None, search_depth: str = "basic") -> list | str:
    """Search the web for current information. topic: "general" or "news". time_range: "day", "week", "month" or
    "year". search_depth: "basic" or "advanced"."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = tavily.search(query, max_results=max_results, topic=topic,
                                     time_range=time_range, search_depth=search_depth)
            return response.get("results")
        except UsageLimitExceededError as e:          # 429
            if attempt == ATTEMPTS:
                return f"Error: Search failed - rate limited after {ATTEMPTS} tries: {e}"
            time.sleep(2 ** attempt)                  # back off: 2s, then 4s
        except Exception as e:                        # 401, timeout, outage, anything else
            return f"Error: Search failed - {e}"
