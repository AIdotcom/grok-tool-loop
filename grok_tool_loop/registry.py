"""Turn plain Python functions into tools: JSON Schema from type hints, descriptions from the docstring."""

from __future__ import annotations

import inspect
import json
import re
import typing
from dataclasses import dataclass
from typing import Any, Callable

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _schema_for(annotation: Any) -> dict:
    origin = typing.get_origin(annotation)
    if annotation in _JSON_TYPES:
        return {"type": _JSON_TYPES[annotation]}
    if origin in (list, tuple):
        args = typing.get_args(annotation)
        return {"type": "array", "items": _schema_for(args[0]) if args else {}}
    if origin is typing.Literal:
        values = list(typing.get_args(annotation))
        return {"type": _JSON_TYPES.get(type(values[0]), "string"), "enum": values}
    if origin in (typing.Union, getattr(__import__("types"), "UnionType", None)):
        non_none = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _schema_for(non_none[0]) if len(non_none) == 1 else {}
    return {"type": "string"}


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """First paragraph is the description; `name: text` lines under `Args:` describe parameters."""
    doc = inspect.cleandoc(doc or "")
    head, _, rest = doc.partition("Args:")
    params = {}
    for line in rest.splitlines():
        m = re.match(r"\s*(\w+)\s*(?:\([^)]*\))?\s*:\s*(.+)", line)
        if m:
            params[m.group(1)] = m.group(2).strip()
    return " ".join(head.split()), params


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., Any]

    def spec(self) -> dict:
        """OpenAI/xAI-compatible `tools` entry."""
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


def tool(func: Callable | None = None, *, name: str | None = None):
    """Decorator: mark a function as a tool. Works bare (`@tool`) or with a custom name (`@tool(name=...)`)."""
    def wrap(f: Callable) -> Callable:
        f.__tool__ = make_tool(f, name=name)
        return f
    return wrap(func) if func else wrap


def make_tool(func: Callable, name: str | None = None) -> Tool:
    hints = typing.get_type_hints(func)
    description, param_docs = _parse_docstring(func.__doc__ or "")
    props, required = {}, []
    for pname, param in inspect.signature(func).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        schema = _schema_for(hints.get(pname, str))
        if pname in param_docs:
            schema["description"] = param_docs[pname]
        if param.default is inspect.Parameter.empty:
            required.append(pname)
        else:
            schema["default"] = param.default
        props[pname] = schema
    parameters = {"type": "object", "properties": props, "required": required, "additionalProperties": False}
    return Tool(name or func.__name__, description, parameters, func)


class ToolError(Exception):
    """Raise inside a tool to send a clean error message back to the model."""


class ToolRegistry:
    def __init__(self, tools: list[Callable | Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.add(t)

    def add(self, t: Callable | Tool) -> None:
        t = t if isinstance(t, Tool) else getattr(t, "__tool__", None) or make_tool(t)
        if t.name in self._tools:
            raise ValueError(f"duplicate tool name: {t.name}")
        self._tools[t.name] = t

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict]:
        return [t.spec() for t in self._tools.values()]

    def call(self, name: str, raw_arguments: str | dict) -> tuple[bool, str]:
        """Run a tool. Returns (ok, text). Never raises: every failure becomes a message the model can read."""
        t = self._tools.get(name)
        if t is None:
            return False, f"error: unknown tool '{name}'. Available: {', '.join(self._tools)}"
        try:
            args = json.loads(raw_arguments or "{}") if isinstance(raw_arguments, str) else dict(raw_arguments)
        except json.JSONDecodeError as exc:
            return False, f"error: arguments are not valid JSON ({exc.msg}). Send a JSON object."
        if not isinstance(args, dict):
            return False, "error: arguments must be a JSON object"
        props, required = t.parameters["properties"], t.parameters["required"]
        unknown = sorted(set(args) - set(props))
        missing = [r for r in required if r not in args]
        if unknown or missing:
            return False, f"error: bad arguments for {name}: missing={missing} unknown={unknown}"
        try:
            result = t.func(**args)
        except ToolError as exc:
            return False, f"error: {exc}"
        except Exception as exc:  # a bug in a tool must not crash the loop
            return False, f"error: {type(exc).__name__}: {exc}"
        return True, result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
