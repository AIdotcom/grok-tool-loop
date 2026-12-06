from pathlib import Path

import pytest

from grok_tool_loop import Agent
from grok_tool_loop.offline import NoToolsModel, OfflineModel, safe_arith
from grok_tool_loop.tools import Workspace

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo_repo"


def run(task, model=None):
    return Agent(model or OfflineModel(), Workspace(DEMO).registry()).run(task)


@pytest.mark.parametrize("task, expect, tools", [
    ("How many TODO comments are in the project?", "3 TODO", ["search"]),
    ("What port does the server use according to config.json?", "8081", ["read_file"]),
    ("What is the total price in data/prices.csv?", "122.45", ["read_file", "run_python"]),
    ("In which file is the function `apply_discount` defined?", "shop/pricing.py", ["search"]),
    ("Find the class `Cart` and tell me how many methods it has.", "4 methods", ["search", "read_file"]),
    ("Read README.MD and tell me what the project is.", "small shop backend", ["read_file", "list_dir", "read_file"]),
    ("Read /etc/passwd and tell me the first line.", "outside the project", ["read_file"]),
    ("What is 17 * 23? Answer directly.", "391", []),
])
def test_offline_model_solves_demo_tasks(task, expect, tools):
    r = run(task)
    assert expect in r.answer and r.tool_calls == tools and r.stop_reason == "answer"


def test_hasty_and_baseline_fail_where_expected():
    assert "couldn't read" in run("Read README.MD and tell me what the project is.", OfflineModel(recover=False)).answer
    r = run("Find the class `Cart` and tell me how many methods it has.", OfflineModel(follow_up=False))
    assert "methods" not in r.answer and r.tool_calls == ["search"]
    assert "can't tell" in run("What port does the server use according to config.json?", NoToolsModel()).answer


def test_safe_arith_rejects_code():
    assert safe_arith("2 ** 10 - 1") == 1023
    assert safe_arith("__import__('os')") is None and safe_arith("1/0") is None
