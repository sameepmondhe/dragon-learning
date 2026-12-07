"""Calculator tools."""
from agent import tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def subtract(a: int, b: int) -> int:
    """Subtract the second integer from the first."""
    return a - b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


@tool
def divide(a: int, b: int) -> float:
    """Divide the first integer by the second. The second must not be zero."""
    if b == 0:
        raise ValueError("cannot divide by zero")
    return a / b
