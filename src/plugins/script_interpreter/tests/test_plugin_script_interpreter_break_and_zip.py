"""break, continue, a loop's else, zip, any and all -- through the real server, as a script is run."""
import pytest
from unittest.mock import AsyncMock, Mock

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from src.plugins.script_interpreter.config import ScriptInterpreterConfig
from src.plugins.script_interpreter.limits import MemoryLimitExceeded, OutputLimitExceeded
from src.plugins.script_interpreter.safe_executor import SafeExecutor
from src.plugins.script_interpreter.server import ScriptInterpreterServer


@pytest.fixture
def server():
    return ScriptInterpreterServer("script_interpreter", Mock(spec=AgentSystemConfig),
                                   ToolServerConfig(type="script_interpreter", enabled=True))


async def run(server, code):
    return await server.call("script_interpreter_execute", {"code": code, "_status": AsyncMock()})


@pytest.mark.parametrize("code", [
    "x = []\nfor i in range(9):\n    if i == 1:\n        continue\n    if i == 4:\n        break\n    x.append(i)",
    "x = 0\nwhile x < 9:\n    x += 1\n    if x < 5:\n        continue\n    break",
    "x = 0\nwhile True:\n    x += 1\n    if x == 7:\n        break",
    # only the inner loop ends
    "x = []\nfor a in range(3):\n    for b in range(3):\n        if b == 1:\n            break\n        x.append((a, b))",
    # else runs when no break ended the loop -- and a break in it belongs to the loop around it
    "x = []\nfor i in range(2):\n    x.append(i)\nelse:\n    x.append('else')",
    "x = []\nfor i in range(2):\n    break\nelse:\n    x.append('else')",
    "x = []\nn = 0\nwhile n < 2:\n    n += 1\nelse:\n    x.append('else')",
    "x = []\nn = 0\nwhile n < 2:\n    break\nelse:\n    x.append('else')",
    "x = []\nfor a in range(3):\n    x.append(a)\n    for b in []:\n        pass\n    else:\n        break",
    # a handler never catches a break, a finally still runs
    "x = []\nfor i in range(3):\n    try:\n        break\n    except Exception:\n        x.append('caught')\n"
    "    except:\n        x.append('bare')\n    finally:\n        x.append('finally')",
    "x = []\nfor i in range(3):\n    try:\n        x.append(1 / (i - 1))\n    except ZeroDivisionError:\n        continue",
    "def f():\n    for i in range(9):\n        if i == 2:\n            break\n    return i\nx = [f() for _ in range(2)]",
    "x = list(zip([1, 2, 3], 'ab'))",
    "x = dict(zip(['a', 'b'], [1, 2]))",
    "x = [list(r) for r in zip(*[[1, 2], [3, 4]])]",
    "x = list(zip())",
    "x = [any([0, 1]), any([]), all([1, 0]), all([]), any(i > 2 for i in range(4)), all(i > 2 for i in range(4))]",
])
async def test_a_script_does_what_python_does(server, code):
    expected = {}
    exec(code, expected)  # the reference: the same lines in Python
    result = await run(server, code + "\nprint(x)")
    assert "error" not in result, result
    assert result["result"].splitlines()[0] == f"Output: {expected['x']}"


@pytest.mark.parametrize("code, line", [
    ("print('ran')\nbreak", 2),
    ("print('ran')\nif True:\n    continue", 3),
    ("def f():\n    break\nfor i in range(2):\n    f()", 2),
    ("for i in range(2):\n    def f():\n        break", 3),
    ("for i in []:\n    pass\nelse:\n    break", 4),
    ("print('ran')\nwhile True:\n    return", 3),
])
async def test_a_stray_break_is_a_syntax_error_and_runs_nothing(server, code, line):
    result = await run(server, code)
    assert result["error"]["category"] == "syntax", result
    assert "outside " in result["error"]["message"]
    assert result["error"]["line_number"] == line
    assert not result.get("output")


async def test_a_while_true_whose_break_never_comes_still_ends(server):
    result = await run(server, "n = 0\nwhile True:\n    n += 1\n    continue\n    break")
    assert "xceeded" in result["error"]["message"], result


async def test_zip_refuses_rows_that_would_fill_the_memory(server):
    result = await run(server, "a = [0] * 100000\nx = zip(*[a] * 1000)")
    assert "too large" in result["error"]["message"], result


@pytest.mark.parametrize("leave", [
    "for i in range(3):\n    try:\n        {fail}\n    finally:\n        {note}\n        continue",
    "while True:\n    try:\n        {fail}\n    finally:\n        {note}\n        break",
    "def f():\n    try:\n        {fail}\n    finally:\n        {note}\n        return 1\nf()",
    "try:\n    try:\n        {fail}\n    finally:\n        {note}\n        raise ValueError('x')\nexcept ValueError:\n    pass",
    # a try inside the cleanup does not cut the cleanup short
    "try:\n    {fail}\nfinally:\n    try:\n        pass\n    finally:\n        pass\n    {note}",
])
@pytest.mark.parametrize("limit", [OutputLimitExceeded, MemoryLimitExceeded])
def test_no_finally_gets_past_a_limit_and_its_cleanup_still_runs(leave, limit):
    executor = SafeExecutor(ScriptInterpreterConfig())
    ran = []

    def fail():
        raise limit("the limit")

    executor.variables.update(fail=fail, note=lambda: ran.append(1))
    result = executor.execute(leave.format(fail="fail()", note="note()") + "\nprint('went on')")
    assert not result["success"] and result["error"]["message"] == "the limit", result
    assert ran == [1]
    assert result["output"] == ""


async def test_a_break_in_finally_still_replaces_an_ordinary_error(server):
    result = await run(server, "for i in range(3):\n    try:\n        1 / 0\n    finally:\n        break\nprint(i)")
    assert result["result"].splitlines()[0] == "Output: 0"
