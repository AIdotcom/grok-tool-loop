"""CLI: python -m grok_tool_loop "task" --root ./project [--offline] [--trace-html run.html]"""

from __future__ import annotations

import argparse
import json
import sys

from .agent import Agent
from .client import GrokClient
from .offline import NoToolsModel, OfflineModel
from .tools import Workspace
from .trace import to_html


def make_client(name: str):
    return {"offline": OfflineModel, "offline-hasty": lambda: OfflineModel(recover=False, follow_up=False),
            "no-tools": NoToolsModel}.get(name, lambda: GrokClient(model=name))()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="grok-tool-loop", description="Ask Grok a question about a folder; it uses tools to find the answer.")
    ap.add_argument("task")
    ap.add_argument("--root", default=".", help="project folder the tools may read (default: current dir)")
    ap.add_argument("--model", default=None, help="xAI model id (default: $GROK_MODEL or grok-4)")
    ap.add_argument("--offline", action="store_true", help="use the rule-based offline stand-in instead of the API")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--no-python", action="store_true", help="do not offer the run_python tool")
    ap.add_argument("--allow-host", action="append", default=[], help="enable http_get for this host (repeatable)")
    ap.add_argument("--json", action="store_true", help="print the full run as JSON")
    ap.add_argument("--trace-html", help="write an HTML trace of the run")
    a = ap.parse_args(argv)

    ws = Workspace(a.root, allow_hosts=a.allow_host)
    client = make_client("offline" if a.offline else (a.model or GrokClient().model))

    def show(step):
        if a.json:
            return
        if step.kind == "tool":
            mark = "✓" if step.ok else "✗"
            first = step.output.splitlines()[0][:100] if step.output else ""
            print(f"  {mark} {step.name}({step.arguments})  →  {first}", file=sys.stderr)

    agent = Agent(client, ws.registry(python=not a.no_python), max_steps=a.max_steps, on_step=show)
    result = agent.run(a.task)
    data = result.to_dict()
    if a.trace_html:
        open(a.trace_html, "w", encoding="utf-8").write(to_html([(a.task, data)]))
    if a.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        u = result.usage
        print(f"\n{result.answer}\n\n[{client.name} · {len(result.tool_calls)} tool calls · "
              f"{u['prompt_tokens'] + u['completion_tokens']} tokens · {result.seconds:.2f}s · stop={result.stop_reason}]")
    return 0 if result.stop_reason == "answer" else 1


if __name__ == "__main__":
    sys.exit(main())
