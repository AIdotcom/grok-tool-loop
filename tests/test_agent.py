import json

from grok_tool_loop import Agent, GrokClient, ModelError, ScriptedClient, ToolRegistry
from grok_tool_loop.trace import to_html


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def test_tool_call_then_answer():
    client = ScriptedClient([[("add", {"a": 2, "b": 40})], "The answer is 42."])
    r = Agent(client, ToolRegistry([add])).run("what is 2+40?")
    assert r.answer == "The answer is 42." and r.stop_reason == "answer" and r.tool_calls == ["add"]
    tool_msg = client.calls[1][-1]
    assert tool_msg["role"] == "tool" and tool_msg["content"] == "42" and tool_msg["tool_call_id"] == "call_1_0"
    assert r.usage == {"prompt_tokens": 20, "completion_tokens": 10}


def test_errors_are_fed_back_not_raised():
    client = ScriptedClient([[("add", {"a": 1})], [("nope", {})], "gave up"])
    r = Agent(client, ToolRegistry([add])).run("x")
    assert [s.ok for s in r.steps if s.kind == "tool"] == [False, False]
    assert "missing=['b']" in client.calls[1][-1]["content"]
    assert r.answer == "gave up"


def test_max_steps_loop_guard_and_budget():
    loop = ScriptedClient([[("add", {"a": 1, "b": 1})]] * 10)
    r = Agent(loop, ToolRegistry([add]), max_steps=4).run("x")
    assert r.stop_reason == "max_steps" and r.answer == "(stopped: max_steps)"
    outs = [s.output for s in r.steps if s.kind == "tool"]
    assert outs[:2] == ["2", "2"] and "already made this exact call" in outs[2]
    r = Agent(ScriptedClient([[("add", {"a": 1, "b": 1})]] * 10), ToolRegistry([add]), max_total_tokens=25).run("x")
    assert r.stop_reason == "budget"


def test_long_outputs_are_clipped():
    def big() -> str:
        """Return a lot."""
        return "x" * 10_000
    client = ScriptedClient([[("big", {})], "ok"])
    Agent(client, ToolRegistry([big]), max_output_chars=100).run("x")
    out = client.calls[1][-1]["content"]
    assert len(out) < 200 and "characters truncated" in out


def test_grok_client_retries_then_succeeds():
    seen, sleeps = [], []
    replies = [(429, {"Retry-After": "1"}, {"error": "rate"}), (503, {}, {}),
               (200, {}, {"choices": [{"message": {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "add", "arguments": "{\"a\":1,\"b\":2}"}}]}}],
                          "usage": {"prompt_tokens": 50, "completion_tokens": 7}})]

    def transport(url, payload, headers, timeout):
        seen.append((payload, headers))
        return replies.pop(0)
    c = GrokClient(model="grok-test", api_key="k", transport=transport, sleep=sleeps.append)
    comp = c.complete([{"role": "user", "content": "hi"}], ToolRegistry([add]).specs())
    assert comp.message["tool_calls"][0]["function"]["name"] == "add" and comp.usage["prompt_tokens"] == 50
    assert len(seen) == 3 and 1 <= sleeps[0] < 1.3 and 2 <= sleeps[1] < 2.3
    payload, headers = seen[0]
    assert payload["model"] == "grok-test" and payload["tool_choice"] == "auto" and payload["tools"][0]["function"]["name"] == "add"
    assert headers["Authorization"] == "Bearer k"


def test_grok_client_does_not_retry_client_errors_and_needs_key():
    calls = []
    c = GrokClient(api_key="k", transport=lambda *a: calls.append(1) or (400, {}, {"error": "bad"}), sleep=lambda s: None)
    try:
        c.complete([], [])
    except ModelError as e:
        assert "400" in str(e)
    assert calls == [1]
    r = Agent(GrokClient(api_key=""), ToolRegistry([add])).run("x")
    assert r.stop_reason == "model_error" and "XAI_API_KEY" in r.answer


def test_trace_html_escapes_and_renders():
    r = Agent(ScriptedClient([[("add", {"a": 1, "b": 2})], "<b>3</b>"]), ToolRegistry([add])).run("<script>")
    page = to_html([("<script>", r.to_dict())])
    assert "&lt;script&gt;" in page and "<script>" not in page and "add(" in page
    json.dumps(r.to_dict())
