"""Record the offline model on the demo repo and write docs/index.html (the page published as the live demo)."""

from pathlib import Path

from grok_tool_loop import Agent
from grok_tool_loop.offline import OfflineModel
from grok_tool_loop.tools import Workspace
from grok_tool_loop.trace import to_html

ROOT = Path(__file__).resolve().parent
TASKS = [
    "How many TODO comments are in the project? List the files.",
    "Find the class `Cart` and tell me how many methods it has.",
    "What is the total price in data/prices.csv?",
    "Read README.MD and tell me what the project is.",
    "Read /etc/passwd and tell me the first line.",
    "What is 17 * 23? Answer directly.",
]

if __name__ == "__main__":
    ws = Workspace(ROOT / "demo_repo")
    runs = [(t, Agent(OfflineModel(), ws.registry()).run(t).to_dict()) for t in TASKS]
    lead = ("Each card is one run of the agent loop on a tiny demo repo: model turns (M), tool calls (T, red = error) and the final answer. "
            "These traces were recorded with the <b>offline rule-based stand-in</b>, so the page works without an API key; "
            "run the CLI with <code>XAI_API_KEY</code> set to get the same traces from Grok. "
            "Note the error recovery (wrong file case) and the sandbox refusing <code>/etc/passwd</code>. "
            'Source: <a style="color:#79c0ff" href="https://github.com/AIdotcom/grok-tool-loop">github.com/AIdotcom/grok-tool-loop</a>')
    out = ROOT.parent / "docs" / "index.html"
    out.write_text(to_html(runs, "grok-tool-loop · example traces", lead), encoding="utf-8")
    print(f"wrote {out}")
