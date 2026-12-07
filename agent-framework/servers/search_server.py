"""Web search over MCP (stdio): the same function as toolbox.search, served to other processes."""
import labkit  # noqa: F401  loads the environment (.env) for this process

from mcp.server.mcpserver import MCPServer  # MCP Python SDK 2.x

from toolbox.search import search_web

mcp = MCPServer("search-tools")
mcp.tool()(search_web.func)

if __name__ == "__main__":
    mcp.run()
