"""Calculator tools over MCP (stdio)."""
from mcp.server.mcpserver import MCPServer  # MCP Python SDK 2.x

mcp = MCPServer("calc-tools")


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@mcp.tool()
def subtract(a: int, b: int) -> int:
    """Subtract the second integer from the first."""
    return a - b


@mcp.tool()
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


@mcp.tool()
def divide(a: int, b: int) -> float:
    """Divide the first integer by the second. The second must not be zero."""
    if b == 0:
        raise ValueError("cannot divide by zero")
    return a / b


if __name__ == "__main__":
    mcp.run()
