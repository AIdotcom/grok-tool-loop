"""Render one or more runs as a self-contained HTML page (no JS libraries, no network)."""

from __future__ import annotations

import html
import json

CSS = """
:root{--bg:#0d1117;--card:#161b22;--ink:#e6edf3;--muted:#8b949e;--line:#30363d;--ok:#3fb950;--err:#f85149;--tool:#d2a8ff;--model:#79c0ff}
*{box-sizing:border-box;min-width:0}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:980px;margin:auto;padding:32px 20px 60px}h1{margin:0 0 4px;font-size:28px}p.lead{color:var(--muted);margin:0 0 24px}
.run{background:var(--card);border:1px solid var(--line);border-radius:12px;margin:0 0 22px;overflow:hidden}
.run>header{padding:14px 18px;border-bottom:1px solid var(--line)}.task{font-weight:600}
.meta{display:flex;flex-wrap:wrap;gap:6px 14px;color:var(--muted);font-size:13px;margin-top:6px}.meta b{color:var(--ink);font-weight:600}
ol{list-style:none;margin:0;padding:8px 18px 4px}li{display:grid;grid-template-columns:28px 1fr;gap:10px;padding:8px 0;border-bottom:1px dashed var(--line)}
li:last-child{border-bottom:0}.dot{width:22px;height:22px;border-radius:50%;display:grid;place-items:center;font-size:11px;font-weight:700;color:#0d1117}
.k-model .dot{background:var(--model)}.k-tool .dot{background:var(--tool)}.k-tool.bad .dot{background:var(--err)}
.head{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px}.head .ms{color:var(--muted)}
pre{margin:6px 0 0;padding:10px;background:#0b0f14;border:1px solid var(--line);border-radius:8px;overflow:auto;max-height:240px;font:12.5px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre-wrap}
.answer{margin:6px 18px 16px;padding:12px 14px;border-left:3px solid var(--ok);background:rgba(63,185,80,.08);border-radius:6px}
.stop-bad{border-left-color:var(--err);background:rgba(248,81,73,.08)}.badge{display:inline-block;padding:1px 8px;border-radius:999px;border:1px solid var(--line);font-size:12px}
details summary{cursor:pointer;color:var(--muted);font-size:13px}
"""


def _step_html(s: dict, last: bool = False) -> str:
    if s["kind"] == "model":
        text = "" if last else s["output"].strip()   # the final turn is shown as the answer below
        body = f"<pre>{html.escape(text)}</pre>" if text else ""
        return f'<li class="k-model"><span class="dot">M</span><div><div class="head">model turn <span class="ms">· {s["ms"]:.0f} ms</span></div>{body}</div></li>'
    try:
        args = json.dumps(json.loads(s["arguments"]), ensure_ascii=False)
    except (TypeError, json.JSONDecodeError):
        args = s["arguments"]
    out = s["output"]
    short = out if len(out) < 900 else out[:900] + " …"
    return (f'<li class="k-tool{"" if s["ok"] else " bad"}"><span class="dot">T</span><div><div class="head">{html.escape(s["name"])}'
            f'({html.escape(args)}) <span class="ms">· {s["ms"]:.0f} ms{"" if s["ok"] else " · error"}</span></div>'
            f'<details{" open" if len(out) < 600 else ""}><summary>result ({len(out)} chars)</summary><pre>{html.escape(short)}</pre></details></div></li>')


def to_html(runs: list[tuple[str, dict]], title: str = "grok-tool-loop · traces", lead: str = "") -> str:
    cards = []
    for task, r in runs:
        u = r.get("usage", {})
        tools = r.get("tool_calls", [])
        meta = (f'<b>{html.escape(r.get("model", ""))}</b><span>{len(tools)} tool calls</span>'
                f'<span>{u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)} tokens</span><span>{r.get("seconds", 0):.2f} s</span>'
                f'<span class="badge">stop: {html.escape(r.get("stop_reason", ""))}</span>')
        all_steps = r.get("steps", [])
        steps = "".join(_step_html(s, i == len(all_steps) - 1) for i, s in enumerate(all_steps))
        bad = " stop-bad" if r.get("stop_reason") != "answer" else ""
        cards.append(f'<section class="run"><header><div class="task">{html.escape(task)}</div><div class="meta">{meta}</div></header>'
                     f'<ol>{steps}</ol><div class="answer{bad}">{html.escape(r.get("answer", ""))}</div></section>')
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main><h1>{html.escape(title)}</h1>'
            f'<p class="lead">{lead}</p>{"".join(cards)}</main></body></html>')
