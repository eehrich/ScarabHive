"""Shifts, ~, global, and calls bound as Python binds them -- what scripts that poke at bits and wrap a tool reached for.

Before: `>>`, `<<`, `~` and `global` were refused; `def f(**k)` and `def f(*a)` lost their parameters; and a keyword
given to a function defined in the script was dropped without a word -- f(1, b=5) ran as f(1).
Through the real server, as a script is run.
"""
import pytest
from unittest.mock import AsyncMock, Mock

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from src.plugins.script_interpreter.server import ScriptInterpreterServer


@pytest.fixture
def server():
    return ScriptInterpreterServer("script_interpreter", Mock(spec=AgentSystemConfig),
                                   ToolServerConfig(type="script_interpreter", enabled=True))


async def value(server, code, name="x"):
    result = await server.call("script_interpreter_execute", {"code": code + f"\nprint({name})", "_status": AsyncMock()})
    assert "error" not in result, result
    first = result["result"].splitlines()[0]
    assert first.startswith("Output: "), result
    return first[len("Output: "):]


async def refusal(server, code):
    result = await server.call("script_interpreter_execute", {"code": code, "_status": AsyncMock()})
    assert "error" in result, result
    return result["error"]["message"]


@pytest.mark.parametrize("code, expected", [
    ("x = 256 >> 4", "16"),
    ("x = 3 << 4", "48"),
    ("x = ~5", "-6"),
    ("x = 1\nx <<= 3\nx >>= 1\nx |= 1\nx ^= 4\nx &= 7", "1"),
    ("x = (0x12345678 >> 16) & 0xff", "52"),
])
async def test_integers_take_shifts_and_the_bit_operators(server, code, expected):
    assert await value(server, code) == expected


async def test_a_shift_too_large_for_the_interpreter_is_refused(server):
    assert "too large" in await refusal(server, "x = 1 << 10**9")


async def test_global_writes_the_name_back_and_a_plain_assignment_stays_local(server):
    code = ("seed = 1\nother = 1\n"
            "def step():\n    global seed\n    seed = seed * 3\n    other = 9\n    return seed\n"
            "step()\nstep()\nx = [seed, other]")
    assert await value(server, code) == "[9, 1]"


@pytest.mark.parametrize("code, expected", [
    ("def f(a, b=2):\n    return a + b\nx = f(1, b=5)", "6"),
    ("def f(a, b=2):\n    return a + b\nx = f(b=1, a=10)", "11"),
    ("def f(*a):\n    return list(a)\nx = f(1, 2)", "[1, 2]"),
    ("def f(**k):\n    return sorted(k)\nx = f(b=1, a=2)", "['a', 'b']"),
    ("def f(a, *, step=3):\n    return a * step\nx = f(2)", "6"),
    ("def f(a, b):\n    return a - b\nx = f(*[5, 2])", "3"),
    ("def f(a, b=0):\n    return a + b\nx = f(1, **{'b': 4})", "5"),
    ("x = sorted([1, 3, 2], **{'reverse': True})", "[3, 2, 1]"),
])
async def test_a_call_binds_its_arguments_as_python_does(server, code, expected):
    assert await value(server, code) == expected


@pytest.mark.parametrize("code, says", [
    ("def f(a):\n    return a\nx = f(1, c=2)", "unexpected keyword argument 'c'"),
    ("def f(a, b):\n    return a\nx = f(1)", "missing a required argument: 'b'"),
    ("def f(*a):\n    return a\nx = f(*'ab')", "* needs a list or tuple"),
])
async def test_a_call_that_does_not_fit_says_why(server, code, says):
    assert says in await refusal(server, code)


@pytest.mark.parametrize("code, expected", [
    # from a function called by a function, to the top level -- not into the caller's own variable
    ("x = 0\ndef g():\n    global x\n    x = 5\ndef f():\n    g()\nf()", "5"),
    ("y = 0\ndef g():\n    global y\n    y = 5\ndef f():\n    y = 1\n    g()\n    return y\nx = [f(), y]", "[1, 5]"),
    ("x = 0\ndef c(k):\n    global x\n    x = x + 1\n    if k > 0:\n        c(k - 1)\nc(3)", "4"),
])
async def test_global_reaches_the_top_level_through_nested_calls(server, code, expected):
    assert await value(server, code) == expected


@pytest.mark.parametrize("code, expected", [
    ("s = {1}\nt = s\ns |= {2}\nx = sorted(t)", "[1, 2]"),
    ("d = {'a': 1}\ne = d\nd |= {'b': 2}\nx = sorted(e)", "['a', 'b']"),
    ("l = [1]\nm = l\nl += [2]\nx = [l, m]", "[[1, 2], [1]]"),
])
async def test_a_set_or_dict_changes_in_place_a_list_still_not(server, code, expected):
    assert await value(server, code) == expected


@pytest.mark.parametrize("code, says", [
    ("def f(a):\n    return a\nx = f(a=1, **{'a': 2})", "multiple values for keyword argument 'a'"),
    ("def f():\n    global _secret\n    _secret = 1\nf()", "Variable name '_secret' is not allowed"),
    ("def f(__builtins__=1):\n    return 1\nx = f()", "Variable name '__builtins__' is not allowed"),
])
async def test_a_name_twice_or_a_forbidden_one_is_refused(server, code, says):
    assert says in await refusal(server, code)


@pytest.mark.parametrize("code, expected", [
    # a lambda is a frame too: what a function it calls writes as global reaches the top level
    ("x = 0\ndef b():\n    global x\n    x = 5\nf = lambda: b()\nf()", "5"),
    ("y = 0\ndef b():\n    global y\n    y = 5\ndef a():\n    global y\n    f = lambda: b()\n    f()\n    return y\nx = [a(), y]",
     "[5, 5]"),
    # a comprehension's loop variable does not take back what a function wrote to the global of that name
    ("def g():\n    global i\n    i = 99\nz = [g() for i in range(3)]\nx = i", "99"),
    ("i = 7\nz = [i for i in range(3)]\nx = i", "7"),
])
async def test_global_through_lambdas_and_comprehensions(server, code, expected):
    assert await value(server, code) == expected


@pytest.mark.parametrize("code, says", [
    # the module has no y: a global y does not read the caller's local of that name
    ("def b():\n    global y\n    return y\ndef a():\n    y = 3\n    return b()\nx = a()", "Name 'y' is not defined"),
    ("x = 1\ndef f(x):\n    global x\n    return x\nz = f(9)", "name 'x' is parameter and global"),
    ("def f(a):\n    return a\nx = f(**{'a': 1}, a=2)", "multiple values for keyword argument 'a'"),
    ("l = [2, 1]\nl.sort(**{'reverse': False}, reverse=True)", "multiple values for keyword argument 'reverse'"),
])
async def test_global_and_keywords_refuse_what_python_refuses(server, code, says):
    assert says in await refusal(server, code)
