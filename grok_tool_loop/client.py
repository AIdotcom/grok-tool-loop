"""Model clients. `GrokClient` talks to the xAI API (OpenAI-compatible); `ScriptedClient` replays canned turns for tests."""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

API_URL = os.environ.get("XAI_API_URL", "https://api.x.ai/v1/chat/completions")
DEFAULT_MODEL = os.environ.get("GROK_MODEL", "grok-4")
RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


class ModelError(RuntimeError):
    pass


@dataclass
class Completion:
    message: dict                     # assistant message: {"role", "content", "tool_calls"?}
    usage: dict = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})
    model: str = ""


class ChatClient(Protocol):
    name: str

    def complete(self, messages: list[dict], tools: list[dict]) -> Completion: ...


def _post_json(url: str, payload: dict, headers: dict, timeout: float) -> tuple[int, dict, dict]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        body = exc.read()
        try:
            data = json.loads(body or b"{}")
        except json.JSONDecodeError:
            data = {"error": body[:300].decode(errors="replace")}
        return exc.code, dict(exc.headers or {}), data


class GrokClient:
    """Chat completions with tools. Retries transient errors with exponential backoff + jitter, honouring Retry-After."""

    def __init__(self, model: str | None = None, api_key: str | None = None, *, url: str = API_URL,
                 temperature: float = 0.2, timeout: float = 120, max_retries: int = 4,
                 transport: Callable[..., tuple[int, dict, dict]] = _post_json, sleep: Callable[[float], None] = time.sleep):
        self.model = model or DEFAULT_MODEL
        self.name = self.model
        self.api_key = api_key or os.environ.get("XAI_API_KEY")
        self.url, self.temperature, self.timeout, self.max_retries = url, temperature, timeout, max_retries
        self._transport, self._sleep = transport, sleep

    def complete(self, messages: list[dict], tools: list[dict]) -> Completion:
        if not self.api_key:
            raise ModelError("XAI_API_KEY is not set (get one at https://console.x.ai), or run with --offline.")
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            payload["tools"], payload["tool_choice"] = tools, "auto"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.max_retries + 1):
            try:
                status, resp_headers, data = self._transport(self.url, payload, headers, self.timeout)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                status, resp_headers, data = 0, {}, {"error": str(exc)}
            if status == 200:
                choice = data["choices"][0]["message"]
                msg = {"role": "assistant", "content": choice.get("content") or ""}
                if choice.get("tool_calls"):
                    msg["tool_calls"] = choice["tool_calls"]
                return Completion(msg, data.get("usage") or {}, data.get("model", self.model))
            if (status not in RETRYABLE and status != 0) or attempt == self.max_retries:
                raise ModelError(f"xAI API error {status}: {json.dumps(data)[:300]}")
            retry_after = {k.lower(): v for k, v in resp_headers.items()}.get("retry-after")
            delay = float(retry_after) if retry_after and str(retry_after).replace(".", "", 1).isdigit() else min(30, 2 ** attempt)
            self._sleep(delay + random.uniform(0, 0.25))
        raise ModelError("unreachable")  # pragma: no cover


class ScriptedClient:
    """Replays a fixed list of assistant turns. Each turn is a str (final answer) or a list of (tool, args) calls."""

    def __init__(self, turns: list, name: str = "scripted"):
        self.turns, self.name, self.calls = list(turns), name, []

    def complete(self, messages: list[dict], tools: list[dict]) -> Completion:
        self.calls.append([dict(m) for m in messages])
        if not self.turns:
            return Completion({"role": "assistant", "content": "(script exhausted)"})
        turn = self.turns.pop(0)
        if isinstance(turn, str):
            return Completion({"role": "assistant", "content": turn}, {"prompt_tokens": 10, "completion_tokens": 5})
        calls = [{"id": f"call_{len(self.calls)}_{i}", "type": "function",
                  "function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a)}} for i, (n, a) in enumerate(turn)]
        return Completion({"role": "assistant", "content": "", "tool_calls": calls}, {"prompt_tokens": 10, "completion_tokens": 5})
