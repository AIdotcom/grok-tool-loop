from typing import Literal

from grok_tool_loop.registry import ToolError, ToolRegistry, make_tool, tool


def weather(city: str, unit: Literal["c", "f"] = "c", days: int = 1, tags: list[str] | None = None) -> dict:
    """Get the forecast for a city.

    Args:
        city: city name, e.g. Lisbon
        unit: temperature unit
    """
    return {"city": city, "unit": unit, "days": days}


def test_schema_from_hints_and_docstring():
    spec = make_tool(weather).spec()["function"]
    assert spec["name"] == "weather" and spec["description"] == "Get the forecast for a city."
    p = spec["parameters"]
    assert p["required"] == ["city"] and p["additionalProperties"] is False
    assert p["properties"]["city"] == {"type": "string", "description": "city name, e.g. Lisbon"}
    assert p["properties"]["unit"]["enum"] == ["c", "f"] and p["properties"]["unit"]["default"] == "c"
    assert p["properties"]["days"]["type"] == "integer"
    assert p["properties"]["tags"]["type"] == "array"


def test_decorator_and_custom_name():
    @tool(name="add_numbers")
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b
    reg = ToolRegistry([add])
    assert reg.names() == ["add_numbers"]
    assert reg.call("add_numbers", '{"a": 2, "b": 3}') == (True, "5")


def test_call_never_raises():
    def boom(x: str) -> str:
        """Fails."""
        raise RuntimeError("kaput")

    def polite(x: str) -> str:
        """Fails cleanly."""
        raise ToolError("x must be positive")

    reg = ToolRegistry([weather, boom, polite])
    ok, msg = reg.call("nope", "{}")
    assert not ok and "unknown tool" in msg and "weather" in msg
    ok, msg = reg.call("weather", "{city: Lisbon")
    assert not ok and "not valid JSON" in msg
    ok, msg = reg.call("weather", '{"town": "Lisbon"}')
    assert not ok and "missing=['city']" in msg and "unknown=['town']" in msg
    assert reg.call("boom", '{"x": "1"}') == (False, "error: RuntimeError: kaput")
    assert reg.call("polite", '{"x": "1"}') == (False, "error: x must be positive")
    ok, msg = reg.call("weather", {"city": "Lisbon", "days": 3})
    assert ok and '"days": 3' in msg
