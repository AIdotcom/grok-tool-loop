import os
from pathlib import Path

import pytest

from grok_tool_loop.registry import ToolError
from grok_tool_loop.tools import Workspace

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo_repo"


@pytest.fixture()
def ws(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n# TODO one\ny = 2\n" + "\n".join(f"line {i}" for i in range(500)))
    (tmp_path / "bin.dat").write_bytes(b"\x00\x01\x02")
    return Workspace(tmp_path, python_timeout=2)


def test_paths_cannot_escape(ws, tmp_path):
    for bad in ["../x", "/etc/passwd", "src/../../x"]:
        with pytest.raises(ToolError, match="outside the project"):
            ws.resolve(bad)
    os.symlink("/etc", tmp_path / "link")
    with pytest.raises(ToolError, match="outside the project"):
        ws.read_file("link/hostname")
    assert ws.resolve("src/../src/a.py") == tmp_path / "src" / "a.py"


def test_read_file_numbers_and_pages(ws):
    out = ws.read_file("src/a.py", start_line=2, max_lines=2)
    assert out.splitlines()[0] == "    2  # TODO one" and "more lines" in out
    with pytest.raises(ToolError, match="no such file"):
        ws.read_file("src/b.py")
    with pytest.raises(ToolError, match="binary"):
        ws.read_file("bin.dat")


def test_search_and_list(ws):
    assert ws.search("TODO") == "src/a.py:2: # TODO one"
    assert "stopped at 3" in ws.search(r"line \d", max_results=3)
    with pytest.raises(ToolError, match="invalid regex"):
        ws.search("(")
    assert ws.list_dir(".").splitlines()[0] == "src/"


def test_run_python_output_errors_and_timeout(ws):
    assert ws.run_python("print(6 * 7)") == "42"
    assert "[exit code 1]" in ws.run_python("raise SystemExit(1)")
    assert "ZeroDivisionError" in ws.run_python("1/0")
    with pytest.raises(ToolError, match="timed out"):
        ws.run_python("while True: pass")


def test_http_get_requires_allowlist(ws):
    with pytest.raises(ToolError, match="host not allowed"):
        ws.http_get("https://example.com/")
    assert "http_get" not in ws.registry().names()
    assert "http_get" in Workspace(DEMO, allow_hosts=["example.com"]).registry().names()
    assert "run_python" not in ws.registry(python=False).names()
