"""Built-in tools, all confined to one project folder. Every limit here is deliberate; see README › Safety."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from .registry import ToolError, ToolRegistry, make_tool

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache"}


class Workspace:
    """A project root plus the tools that may touch it."""

    def __init__(self, root: str | os.PathLike, *, allow_hosts: list[str] | None = None, python_timeout: float = 5.0,
                 max_file_bytes: int = 200_000):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ValueError(f"workspace root does not exist: {self.root}")
        self.allow_hosts = {h.lower() for h in (allow_hosts or [])}
        self.python_timeout, self.max_file_bytes = python_timeout, max_file_bytes

    # ── path guard ────────────────────────────────────────────────────────────
    def resolve(self, path: str) -> Path:
        p = (self.root / path).resolve()          # resolves "..", and symlinks that point outside
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"'{path}' is outside the project folder; only paths inside it are allowed")
        return p

    def rel(self, p: Path) -> str:
        return str(p.relative_to(self.root)) or "."

    # ── tools ─────────────────────────────────────────────────────────────────
    def list_dir(self, path: str = ".") -> str:
        """List files and folders in a project directory (folders end with /).

        Args:
            path: directory relative to the project root
        """
        d = self.resolve(path)
        if not d.is_dir():
            raise ToolError(f"'{path}' is not a directory")
        items = sorted(d.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        lines = [self.rel(p) + ("/" if p.is_dir() else f"  ({p.stat().st_size} B)") for p in items if p.name not in SKIP_DIRS]
        return "\n".join(lines) or "(empty)"

    def read_file(self, path: str, start_line: int = 1, max_lines: int = 400) -> str:
        """Read a text file from the project, with line numbers.

        Args:
            path: file path relative to the project root
            start_line: first line to return (1-based)
            max_lines: maximum number of lines to return
        """
        f = self.resolve(path)
        if not f.is_file():
            raise ToolError(f"no such file: '{path}'. Use list_dir or search to find the right path")
        if f.stat().st_size > self.max_file_bytes:
            raise ToolError(f"'{path}' is {f.stat().st_size} bytes; read it in parts with start_line/max_lines")
        raw = f.read_bytes()
        if b"\x00" in raw[:4096]:
            raise ToolError(f"'{path}' looks binary")
        lines = raw.decode("utf-8", errors="replace").splitlines()
        start = max(1, start_line)
        chunk = lines[start - 1:start - 1 + max(1, max_lines)]
        body = "\n".join(f"{i:>5}  {line}" for i, line in enumerate(chunk, start))
        more = len(lines) - (start - 1 + len(chunk))
        return body + (f"\n… {more} more lines" if more > 0 else "")

    def search(self, pattern: str, path: str = ".", max_results: int = 50) -> str:
        """Search the project for a regular expression; returns file:line: text matches.

        Args:
            pattern: Python regular expression, e.g. "def \\w+_total" or "TODO"
            path: folder or file to search, relative to the project root
            max_results: stop after this many matches
        """
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise ToolError(f"invalid regex: {exc}") from None
        base, hits = self.resolve(path), []
        files = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file() and not (SKIP_DIRS & set(p.parts)))
        for f in files:
            if f.stat().st_size > self.max_file_bytes:
                continue
            try:
                text = f.read_text("utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{self.rel(f)}:{n}: {line.strip()[:200]}")
                    if len(hits) >= max_results:
                        return "\n".join(hits) + f"\n… stopped at {max_results} matches"
        return "\n".join(hits) or "no matches"

    def run_python(self, code: str) -> str:
        """Run a short Python snippet in a separate process (project folder as working directory) and return stdout/stderr.

        Args:
            code: Python source; print() what you want to see
        """
        def limits():  # POSIX only: cap CPU seconds, memory and process count for the child
            import resource
            t = int(self.python_timeout) + 1
            resource.setrlimit(resource.RLIMIT_CPU, (t, t))
            resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
            resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        try:
            proc = subprocess.run([sys.executable, "-I", "-c", code], cwd=self.root, capture_output=True, text=True,
                                  timeout=self.python_timeout, env={"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8"},
                                  preexec_fn=limits if os.name == "posix" else None)
        except subprocess.TimeoutExpired:
            raise ToolError(f"timed out after {self.python_timeout}s") from None
        out = (proc.stdout or "") + (f"\n[stderr]\n{proc.stderr}" if proc.stderr else "")
        return (out.strip() or "(no output)") + ("" if proc.returncode == 0 else f"\n[exit code {proc.returncode}]")

    def http_get(self, url: str) -> str:
        """Fetch a URL over HTTPS (only hosts on the allowlist) and return up to 20 kB of text.

        Args:
            url: full https:// URL
        """
        u = urllib.parse.urlparse(url)
        if u.scheme != "https" or (u.hostname or "").lower() not in self.allow_hosts:
            raise ToolError(f"host not allowed. Allowed: {sorted(self.allow_hosts) or 'none'}")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "grok-tool-loop"}), timeout=15) as r:
            return r.read(20_000).decode("utf-8", errors="replace")

    def registry(self, *, python: bool = True) -> ToolRegistry:
        reg = ToolRegistry([make_tool(self.list_dir), make_tool(self.read_file), make_tool(self.search)])
        if python:
            reg.add(make_tool(self.run_python))
        if self.allow_hosts:
            reg.add(make_tool(self.http_get))
        return reg
