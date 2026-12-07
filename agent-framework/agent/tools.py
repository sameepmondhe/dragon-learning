"""Tools: a function plus the name, description and schema the model needs, all run the same way:
await tool(context, **arguments). Local functions use @tool; MCP servers' tools are wrapped by load_mcp_tools."""
import inspect

from mcp import ClientSession, StdioServerParameters
from pydantic import TypeAdapter
from mcp.client.stdio import stdio_client

TYPE_MAP = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def function_to_input_schema(func) -> dict:
    """Type hints → JSON schema for the parameters. A `context` parameter is left out: the model never fills it."""
    properties, required = {}, []
    for p in inspect.signature(func).parameters.values():
        if p.name == "context":
            continue
        if p.annotation in TYPE_MAP:
            properties[p.name] = {"type": TYPE_MAP[p.annotation]}
        elif p.annotation is inspect.Parameter.empty:
            properties[p.name] = {"type": "string"}
        else:                                                    # Pydantic models, list[int], Optional[...]
            properties[p.name] = TypeAdapter(p.annotation).json_schema()
        if p.default is inspect.Parameter.empty:
            required.append(p.name)
    return {"type": "object", "properties": properties, "required": required}


def format_tool_definition(name: str, description: str, parameters: dict) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


class Tool:
    """A function plus the facts the LLM needs about it, read off the function unless given."""

    def __init__(self, func, name: str | None = None, description: str | None = None,
                 tool_definition: dict | None = None):
        self.func = func
        signature = inspect.signature(func)
        self.needs_context = "context" in signature.parameters                  # checked once, at creation
        self.validators = {p.name: TypeAdapter(p.annotation) for p in signature.parameters.values()
                           if p.name != "context" and p.annotation is not inspect.Parameter.empty
                           and p.annotation not in TYPE_MAP}
        self.name = name or func.__name__
        self.description = description if description is not None else (func.__doc__ or "").strip()
        self.tool_definition = tool_definition or format_tool_definition(
            self.name, self.description, function_to_input_schema(func))

    async def __call__(self, context, **kwargs):
        for name, adapter in self.validators.items():           # raises if the arguments don't fit
            if name in kwargs:
                kwargs[name] = adapter.validate_python(kwargs[name])
        result = self.func(context=context, **kwargs) if self.needs_context else self.func(**kwargs)
        if inspect.iscoroutine(result):
            result = await result
        return result


def tool(func=None, *, name: str | None = None, description: str | None = None):
    """@tool or @tool(name=..., description=...): a Tool, in one line."""
    if func is not None:                                     # @tool, or tool(f, name=…, description=…)
        return Tool(func, name=name, description=description)
    return lambda f: Tool(f, name=name, description=description)   # with options: returns the decorator


async def load_mcp_tools(connection: dict) -> list[Tool]:
    """Discover a server's tools and wrap each one as a Tool, with the server's own schema."""
    async with stdio_client(StdioServerParameters(**connection)) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
    return [_create_mcp_tool(t, connection) for t in listed.tools]


def _create_mcp_tool(mcp_tool, connection: dict) -> Tool:
    async def call_mcp(**kwargs):                            # opens a new connection per call
        async with stdio_client(StdioServerParameters(**connection)) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(mcp_tool.name, kwargs)
        text = "\n".join(c.text for c in result.content if hasattr(c, "text"))
        if result.is_error:                                      # the server reported a failure
            raise RuntimeError(text)
        return text

    definition = format_tool_definition(mcp_tool.name, mcp_tool.description or "",
                                        mcp_tool.input_schema)
    return Tool(func=call_mcp, name=mcp_tool.name, description=mcp_tool.description or "",
                tool_definition=definition)
