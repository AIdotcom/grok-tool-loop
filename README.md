# grok-tool-loop

**A small, dependency-free tool-calling agent for the xAI Grok API.** Under 900 lines of plain Python (half of it tools, tests aside) cover the parts that matter in a real agent: the tool loop, schemas generated from type hints, sandboxed tools, retries with backoff, loop guards, token budgets and readable traces.

**▶ Example traces:** https://huggingface.co/spaces/BetaZeta/grok-tool-loop

![A trace: the agent reads a file with the wrong case, gets an error, lists the folder and recovers](docs/screenshot.png)

```bash
pip install git+https://github.com/AIdotcom/grok-tool-loop
export XAI_API_KEY=...            # https://console.x.ai
grok-tool-loop "Which function applies discount codes, and what codes exist?" --root ./my-project --trace-html run.html
```

The CLI prints each tool call as it happens, then the answer. The run below used the offline stand-in, so you can reproduce it without a key:

```
$ grok-tool-loop 'Find the class `Cart` and tell me how many methods it has.' --root examples/demo_repo --offline
  ✓ search({"pattern": "^\\s*(def|class)\\s+Cart\\b"})  →  shop/cart.py:4: class Cart:
  ✓ read_file({"path": "shop/cart.py"})  →      1  from .pricing import apply_discount

`Cart` is defined in shop/cart.py (line 4). The class has 4 methods: __init__, add, subtotal, total.

[offline-heuristic · 2 tool calls · 833 tokens · 0.00s · stop=answer]
```

## Why another agent loop?

Frameworks hide the loop. This one is short enough to read in one sitting, and each decision has a reason behind it:

| Concern | What happens here |
|---|---|
| **Tool schemas** | `@tool` turns type hints, including `Literal`, `list[str]` and defaults, into JSON Schema with `additionalProperties: false`. Parameter descriptions come from the docstring's `Args:` section. |
| **Bad tool calls** | Unknown tools, invalid JSON, missing or unexpected arguments and exceptions inside a tool all go back to the model as a readable `error: …` message. The loop never crashes on them, so the model can correct itself. |
| **Runaway loops** | A step limit, an optional token budget, and a guard that refuses the third identical call. |
| **Huge outputs** | Tool results are clipped head and tail (`max_output_chars`) so one log file can't eat the context. |
| **Flaky API** | Retries on 408/409/429/5xx and network errors use exponential backoff with jitter and honour `Retry-After`. Other 4xx errors fail fast. |
| **Observability** | Every model turn and tool call is a `Step` with timing. `RunResult.to_dict()` is JSON, and `trace.to_html()` renders a self-contained page. |

## Built-in tools and safety

`Workspace(root)` exposes `list_dir`, `read_file` (line numbers and paging), `search` (regex across the project), `run_python`, and `http_get` (only for hosts you allow with `--allow-host`).

- **Paths are confined to the project folder.** `..`, absolute paths and symlinks that resolve outside are refused, and the tests cover this.
- **`run_python` runs in a child process** with `python -I`, an empty environment, a wall-clock timeout, and CPU, memory and process limits (POSIX `rlimit`). This limits accidents, but it is **not a security boundary**: for untrusted prompts, run the whole agent in a container without network.
- Binary files and oversized files are refused rather than dumped into the context.

## Add your own tool

```python
from grok_tool_loop import Agent, GrokClient, tool
from grok_tool_loop.tools import Workspace

@tool
def days_until(date: str) -> int:
    """Number of days from today until a date.

    Args:
        date: ISO date, e.g. 2027-01-01
    """
    ...

tools = Workspace(".").registry()
tools.add(days_until)
print(Agent(GrokClient(), tools).run("How many days until 2027-01-01?").answer)
```

## Offline mode

`--offline` swaps the API for `OfflineModel`, a small **rule-based planner, not a language model**. It spots paths, `identifiers`, TODOs and arithmetic in the task and calls the same tools Grok would. It exists so that the CLI, the tests, CI and the companion project [agent-evals](https://github.com/AIdotcom/agent-evals) run with no key and no network. `offline-hasty`, which skips error recovery and follow-up reads, and `no-tools` are deliberately weaker variants for comparison.

## Development

```bash
pip install -e ".[dev]"
pytest -q          # 25 tests: schemas, sandbox escapes, timeouts, retries, loop guard, budget, trace escaping
python examples/make_demo.py   # regenerates docs/index.html
```

Python ≥ 3.10, standard library only. MIT licensed.
