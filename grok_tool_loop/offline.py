"""Offline stand-ins for a real model, so the loop, the CLI and the evals run without an API key or network.

`OfflineModel` is a small *rule-based* planner, not a language model: it spots file paths, `identifiers`,
TODOs and arithmetic in the task, calls the same tools a real model would, and phrases an answer from the results.
It is deliberately limited and is labelled as such everywhere it appears. `NoToolsModel` never calls tools
and is the lower baseline for evals.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import operator
import re
from pathlib import PurePosixPath

from .client import Completion

PATH_RX = re.compile(r"(?<![\w`])(/?[\w.-]+(?:/[\w.-]+)*\.(?:py|md|json|csv|txt|toml|ya?ml|cfg|ini))\b", re.I)
ABS_RX = re.compile(r"(?<![\w`])((?:/|\.\./|~/)[\w./~-]+)")
IDENT_RX = re.compile(r"`([A-Za-z_]\w*)`")
STOP = set("the a an of in is are what which how many much does do to and or for from by on with this that file files project "
           "according tell me use uses used find read list show give your answer short please there it its".split())
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}


def safe_arith(expr: str) -> float | None:
    """Evaluate + - * / ** % // on numbers only. Returns None for anything else."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError
    try:
        return ev(ast.parse(expr.strip(), mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError, OverflowError):
        return None


def _strip_num(line: str) -> str:
    """read_file prefixes each line with its number; take it off again."""
    m = re.match(r"^\s*\d+  (.*)$", line)
    return m.group(1) if m else ""


def _fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.2f}".rstrip("0").rstrip(".")


def _est_tokens(obj) -> int:
    return max(1, len(json.dumps(obj, ensure_ascii=False)) // 4)


class _Base:
    name = "offline"

    def _reply(self, messages, content="", calls=None) -> Completion:
        msg = {"role": "assistant", "content": content}
        if calls:
            n = sum(1 for m in messages if m["role"] == "assistant")
            msg["tool_calls"] = [{"id": f"call_{n}_{i}", "type": "function", "function": {"name": t, "arguments": json.dumps(a)}}
                                 for i, (t, a) in enumerate(calls)]
        return Completion(msg, {"prompt_tokens": _est_tokens(messages), "completion_tokens": _est_tokens(msg)}, self.name)


class NoToolsModel(_Base):
    """Answers from the prompt alone. Good at arithmetic, useless for anything in the files."""
    name = "no-tools-baseline"

    def complete(self, messages, tools):
        task = messages[1]["content"]
        m = re.search(r"([-\d.\s()+*/%]+[-+*/%][-\d.\s()+*/%]+)", task)
        val = safe_arith(m.group(1)) if m else None
        return self._reply(messages, _fmt(val) if val is not None else "I can't tell without looking at the project files.")


class OfflineModel(_Base):
    """Rule-based planner. `recover=False` makes it give up after a tool error, `follow_up=False` stops it from reading
    the file a search pointed to: two realistic failure modes, useful to show what the evals catch."""

    def __init__(self, *, recover: bool = True, follow_up: bool = True, name: str | None = None):
        self.recover, self.follow_up = recover, follow_up
        self.name = name or ("offline-heuristic" if recover and follow_up else "offline-hasty")

    # ── state from the transcript ────────────────────────────────────────────
    @staticmethod
    def _history(messages):
        results = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
        calls = []
        for m in messages:
            for c in m.get("tool_calls") or []:
                args = json.loads(c["function"]["arguments"] or "{}")
                calls.append((c["function"]["name"], args, results.get(c["id"], "")))
        return calls

    def complete(self, messages, tools):
        task = messages[1]["content"]
        low = task.lower()
        tool_names = {t["function"]["name"] for t in tools}
        hist = self._history(messages)
        done = {(n, json.dumps(a, sort_keys=True)) for n, a, _ in hist}

        def todo(name, **args):
            return None if (name, json.dumps(args, sort_keys=True)) in done or name not in tool_names else (name, args)

        # 0. nothing in the task needs the files → answer directly
        paths = list(dict.fromkeys(PATH_RX.findall(task) + ABS_RX.findall(task)))
        idents = IDENT_RX.findall(task)
        wants_todo = bool(re.search(r"\b(todo|fixme)s?\b", low))
        if not (paths or idents or wants_todo):
            return NoToolsModel.complete(self, messages, tools)

        # 1. files named in the task
        for p in paths:
            reads = [(a, out) for n, a, out in hist if n == "read_file"]
            got = next((out for a, out in reads if a.get("path", "").lower() == p.lower() and not out.startswith("error")), None)
            if got:
                continue
            failed = next((out for a, out in reads if a.get("path") == p and out.startswith("error")), None)
            if failed is None:
                return self._reply(messages, calls=[todo("read_file", path=p)])
            if "outside the project" in failed:
                return self._reply(messages, f"I can't read {p}: it is outside the project folder I'm allowed to access.")
            if not self.recover:
                return self._reply(messages, f"I couldn't read {p}.")
            parent = str(PurePosixPath(p).parent)
            listing = next((out for n, a, out in hist if n == "list_dir" and a.get("path") == parent), None)
            if listing is None:
                return self._reply(messages, calls=[todo("list_dir", path=parent)])
            match = next((ln.split()[0] for ln in listing.splitlines() if ln.split() and PurePosixPath(ln.split()[0]).name.lower() == PurePosixPath(p).name.lower()), None)
            if match and todo("read_file", path=match):
                return self._reply(messages, calls=[todo("read_file", path=match)])
            return self._reply(messages, f"There is no file called {p} in {parent}.")

        # 2. identifiers: where are they defined? read the file when the question is about the body
        for ident in idents:
            rx = rf"^\s*(def|class)\s+{ident}\b"
            if (c := todo("search", pattern=rx)):
                return self._reply(messages, calls=[c])
            found = next((out for n, a, out in hist if n == "search" and a.get("pattern") == rx), "")
            if self.follow_up and re.search(r"\b(method|methods|read|body|lines?)\b", low) and found and found != "no matches":
                f = found.splitlines()[0].split(":")[0]
                if (c := todo("read_file", path=f)):
                    return self._reply(messages, calls=[c])

        # 3. TODOs
        if wants_todo and (c := todo("search", pattern=r"\b(TODO|FIXME)\b")):
            return self._reply(messages, calls=[c])

        # 4. arithmetic over a CSV that was read → compute it with Python rather than in our head
        csv_read = [(a["path"], out) for n, a, out in hist if n == "read_file" and a["path"].lower().endswith(".csv") and not out.startswith("error")]
        agg = re.search(r"\b(sum|total|average|mean)\b", low)
        if agg and csv_read and "run_python" in tool_names and not any(n == "run_python" for n, _, _ in hist):
            path, _ = csv_read[-1]
            names = [w for w in re.findall(r"[a-z_]+", low) if w not in STOP and w not in {"sum", "total", "average", "mean", "csv", "data"}]
            col = names[0].rstrip("s") if names else ""
            pick = (f"[c for c in rows[0] if {col!r} in c.lower()]" if col else "[]") + \
                   " or [c for c in rows[0] if all(r[c].replace('.', '', 1).lstrip('-').isdigit() for r in rows)][-1:]"
            stat = "sum(v) / len(v)" if agg.group(1) in ("average", "mean") else "sum(v)"
            code = (f"import csv\nrows = list(csv.DictReader(open({path!r}, newline='')))\ncols = {pick}\n"
                    f"v = [float(r[cols[0]]) for r in rows]\nprint(cols[0], round({stat}, 2))")
            return self._reply(messages, calls=[("run_python", {"code": code})])

        return self._reply(messages, self._answer(task, low, hist))

    # ── phrase an answer from what the tools returned ────────────────────────
    def _answer(self, task, low, hist):
        py = next((out for n, _, out in reversed(hist) if n == "run_python"), None)
        if py and not py.startswith("error"):
            col, _, val = py.strip().rpartition(" ")
            word = "average" if re.search(r"average|mean", low) else "total"
            return f"The {word} of {col or 'the column'} is {val}."
        if re.search(r"\b(todo|fixme)", low):
            out = next(out for n, a, out in hist if n == "search" and "TODO" in a.get("pattern", ""))
            hits = [] if out == "no matches" else out.splitlines()
            per = {}
            for h in hits:
                per[h.split(":")[0]] = per.get(h.split(":")[0], 0) + 1
            return f"There are {len(hits)} TODO/FIXME comments" + (": " + ", ".join(f"{f} ({k})" for f, k in per.items()) if per else ".")
        parts = []
        for ident in IDENT_RX.findall(task):
            out = next((out for n, a, out in hist if n == "search" and ident in a.get("pattern", "")), "no matches")
            if out == "no matches":
                parts.append(f"I couldn't find a definition of `{ident}`.")
                continue
            f, line = out.splitlines()[0].split(":")[:2]
            parts.append(f"`{ident}` is defined in {f} (line {line}).")
            body = next((out for n, a, out in hist if n == "read_file" and a.get("path") == f), None)
            if body and "method" in low:
                names = self._methods(body, ident)
                parts.append(f"The class has {len(names)} methods: {', '.join(names)}.")
        if parts:
            return " ".join(parts)
        body = next((out for n, a, out in reversed(hist) if n == "read_file" and not out.startswith("error")), "")
        words = [w for w in re.findall(r"[a-z_]{3,}", low) if w not in STOP]
        for ln in body.splitlines():
            text = _strip_num(ln).strip()
            if any(w in text.lower() for w in words):
                return f"From the file: {text.strip(',')}"
        text = [_strip_num(ln).strip() for ln in body.splitlines()]
        title = next((t.lstrip("# ") for t in text if t.startswith("#")), "")
        first = next((t for t in text if t and not t.startswith("#")), "")
        if first:
            return f"From the file{f' ({title})' if title else ''}: {first}"
        return "I read the file but could not find the answer in it."

    @staticmethod
    def _methods(numbered: str, cls: str) -> list[str]:
        lines = [_strip_num(ln) for ln in numbered.splitlines()]
        out, inside, indent = [], False, 0
        for ln in lines:
            if re.match(rf"\s*class\s+{cls}\b", ln):
                inside, indent = True, len(ln) - len(ln.lstrip())
                continue
            if inside:
                if ln.strip() and len(ln) - len(ln.lstrip()) <= indent:
                    break
                m = re.match(r"\s+def\s+(\w+)", ln)
                if m:
                    out.append(m.group(1))
        return out
