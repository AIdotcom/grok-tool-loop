"""grok-tool-loop: a small, dependency-free tool-calling agent for the xAI Grok API."""

from .agent import Agent, RunResult
from .client import GrokClient, ModelError, ScriptedClient
from .registry import ToolRegistry, tool

__all__ = ["Agent", "RunResult", "GrokClient", "ScriptedClient", "ModelError", "ToolRegistry", "tool"]
__version__ = "0.1.0"
