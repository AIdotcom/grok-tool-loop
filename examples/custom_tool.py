"""Add your own tool in a few lines: type hints become the JSON schema, the docstring becomes the description.

    XAI_API_KEY=... python examples/custom_tool.py
"""

import datetime as dt

from grok_tool_loop import Agent, GrokClient, tool
from grok_tool_loop.tools import Workspace


@tool
def days_until(date: str) -> int:
    """Number of days from today until a date.

    Args:
        date: ISO date, e.g. 2027-01-01
    """
    return (dt.date.fromisoformat(date) - dt.date.today()).days


if __name__ == "__main__":
    tools = Workspace("examples/demo_repo").registry()
    tools.add(days_until)
    result = Agent(GrokClient(), tools).run("How many days are left until 2027-01-01? Also, which port does config.json set?")
    print(result.answer)
    for step in result.steps:
        if step.kind == "tool":
            print(" -", step.name, step.arguments, "→", step.output[:60].replace("\n", " "))
