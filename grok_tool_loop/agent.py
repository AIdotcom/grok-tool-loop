"""The loop: ask the model, run the tools it asks for, feed results back, stop on a final answer or a budget."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

from .client import ChatClient, ModelError
from .registry import ToolRegistry

SYSTEM = (
    "You are a careful engineering assistant working inside a sandboxed project folder. "
    "Use the tools to look things up instead of guessing; paths are relative to the project root. "
    "If a tool returns an error, read it and try a different approach. "
    "When you know the answer, reply with a short final answer and no tool calls."
)


@dataclass
class Step:
    index: int
    kind: str                 # "model" | "tool"
    name: str = ""
    arguments: str = ""
    ok: bool = True
    output: str = ""
    ms: float = 0.0


@dataclass
class RunResult:
    answer: str
    stop_reason: str          # "answer" | "max_steps" | "model_error" | "budget"
    steps: list[Step] = field(default_factory=list)
    usage: dict = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})
    model: str = ""
    seconds: float = 0.0

    @property
    def tool_calls(self) -> list[str]:
        return [s.name for s in self.steps if s.kind == "tool"]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tool_calls"] = self.tool_calls
        return d


class Agent:
    def __init__(self, client: ChatClient, tools: ToolRegistry, *, system: str = SYSTEM, max_steps: int = 8,
                 max_output_chars: int = 6000, max_total_tokens: int | None = None, on_step=None):
        self.client, self.tools, self.system = client, tools, system
        self.max_steps, self.max_output_chars, self.max_total_tokens = max_steps, max_output_chars, max_total_tokens
        self.on_step = on_step or (lambda step: None)

    def _clip(self, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        half = self.max_output_chars // 2
        return f"{text[:half]}\n… [{len(text) - self.max_output_chars} characters truncated] …\n{text[-half:]}"

    def run(self, task: str) -> RunResult:
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": task}]
        result = RunResult(answer="", stop_reason="max_steps", model=getattr(self.client, "name", ""))
        seen: dict[tuple[str, str], int] = {}
        t0 = time.perf_counter()
        for turn in range(self.max_steps):
            m0 = time.perf_counter()
            try:
                completion = self.client.complete(messages, self.tools.specs())
            except ModelError as exc:
                result.stop_reason, result.answer = "model_error", str(exc)
                break
            for k in ("prompt_tokens", "completion_tokens"):
                result.usage[k] = result.usage.get(k, 0) + int((completion.usage or {}).get(k, 0))
            msg = completion.message
            messages.append(msg)
            step = Step(len(result.steps), "model", output=msg.get("content", ""), ms=(time.perf_counter() - m0) * 1000)
            result.steps.append(step); self.on_step(step)
            calls = msg.get("tool_calls") or []
            if not calls:
                result.answer, result.stop_reason = (msg.get("content") or "").strip(), "answer"
                break
            for call in calls:
                fn = call.get("function", {})
                name, args = fn.get("name", ""), fn.get("arguments", "{}")
                key = (name, json.dumps(json.loads(args), sort_keys=True) if _is_json(args) else args)
                seen[key] = seen.get(key, 0) + 1
                t1 = time.perf_counter()
                if seen[key] > 2:   # loop guard: the model keeps asking the same thing
                    ok, out = False, "error: you already made this exact call twice; the result will not change. Try something else or answer."
                else:
                    ok, out = self.tools.call(name, args)
                out = self._clip(out)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": out})
                step = Step(len(result.steps), "tool", name, args, ok, out, (time.perf_counter() - t1) * 1000)
                result.steps.append(step); self.on_step(step)
            total = result.usage["prompt_tokens"] + result.usage["completion_tokens"]
            if self.max_total_tokens and total > self.max_total_tokens:
                result.stop_reason = "budget"
                break
        if result.stop_reason in ("max_steps", "budget") and not result.answer:
            result.answer = f"(stopped: {result.stop_reason})"
        result.seconds = time.perf_counter() - t0
        return result


def _is_json(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except (TypeError, json.JSONDecodeError):
        return False
