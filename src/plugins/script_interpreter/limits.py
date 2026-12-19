"""What the sandbox bounds and how it measures it: the size estimates, the memory reading, the limit exceptions, the control-flow signals and the parser."""
from __future__ import annotations

import ast
import operator
import sys

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is a core dependency
    psutil = None

#: Seeded into every sandbox's variable table so ``isinstance(x, int)`` works.
#: They are NOT user variables: anything that counts or lists variables has to
#: subtract them, or a script that assigned one name reports nine -- which is
#: what the status line and the "Variables:" output block both did.
_SEEDED_TYPES = {
    'int': int,
    'str': str,
    'float': float,
    'bool': bool,
    'list': list,
    'dict': dict,
    'tuple': tuple,
    'set': set,
}


SEEDED_TYPE_NAMES = frozenset(_SEEDED_TYPES)


#: The seeded types by identity: `f = set; f(big)` must meet the same guard
#: as `set(big)` -- keyed on the called NAME, the alias walked past it.
_SEEDED_BY_TYPE = {t: n for n, t in _SEEDED_TYPES.items()}


#: Largest int an arithmetic operation may produce or work on, in bits (about
#: 60,000 decimal digits). One big-int C call holds the GIL for its whole run:
#: measured, a 100,000-bit square takes ~1.5 ms, a 2,000,000-bit one 160 ms,
#: and `%` grows quadratically from there -- the event loop of the whole
#: process stood still for seconds.
_MAX_INT_BITS = 200_000


#: The binary operators a script may use, for `a op b` and `a op= b` alike (on sets, | & ^ are union and so on).
_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.BitOr: operator.or_, ast.BitAnd: operator.and_, ast.BitXor: operator.xor,
    ast.LShift: operator.lshift, ast.RShift: operator.rshift,
}


#: `s |= t` and the like change a set or dict in place, as in Python (another name for it sees the change). Not
#: lists: `l += x` extends with any iterable, past the size guard, which checks only what `+` would take.
_INPLACE_ON_CONTAINERS = {
    ast.BitOr: operator.ior, ast.BitAnd: operator.iand, ast.BitXor: operator.ixor, ast.Sub: operator.isub,
}


#: Three-argument pow(): the exponent's and the modulus's bit lengths. 1024/1024
#: took ~2 ms, 8192/8192 over 700 ms.
_MAX_POWMOD_BITS = 2048


#: Items one sort may order.
_MAX_SORT_LEN = 1_000_000


#: Text methods whose result can be much longer than their inputs.
_GROWING_STR_METHODS = frozenset({"ljust", "rjust", "center", "zfill", "replace", "join"})


#: List methods guarded the same way.
_GUARDED_LIST_METHODS = frozenset({"extend", "sort"})


#: round(int, -n) computes 10**n in C.
_MAX_ROUND_DIGITS = 60_000


#: Estimated text size of what one aggregate C call (sum, min, max, set,
#: sorted, the statistics) walks: summing or hashing 6.5 million copies of a
#: 200,000-bit int is one call of many seconds.
_MAX_CONTENT_CHARS = 30_000_000


#: Growth of the process's resident memory during one script, and how often
#: it is read. A loop that keeps what it builds grew by ~6.4 GB/s.
_MEMORY_FUSE_MB = 1024


_MEMORY_CHECK_SECONDS = 0.05

#: Calls of the script's own functions and lambdas open at once. Counted by the sandbox itself: left to
#: Python's frame limit, the depth a script got hung on how many interpreter frames one of its nodes cost
#: (a dispatch through a table cost one more and cut it from about 250 to 140).
MAX_CALL_DEPTH = 300
#: Interpreter frames one script call may take, the nodes of its body included, with room to spare.
_FRAMES_PER_CALL = 16


def ensure_frame_headroom():
    """Raise Python's recursion limit so MAX_CALL_DEPTH script calls fit. Only ever raised: the limit is the
    process's, and lowering it again would cut a script running in another thread."""
    needed = MAX_CALL_DEPTH * _FRAMES_PER_CALL + 1000
    if sys.getrecursionlimit() < needed:
        sys.setrecursionlimit(needed)


def estimate_text_size(value, limit):
    """About how many characters ``str``/``repr``/JSON of ``value`` takes.

    Walks containers iteratively and stops as soon as the count passes
    ``limit`` (the result is then > limit): turning a container into text is
    one C call, and ``str([10**4000] * 6_500_000)`` would take ~19 minutes and
    26 GB before any check after it. A cycle only adds up and ends the walk.
    """
    total = 0
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            total += len(v) + 2
        elif isinstance(v, bool) or v is None:
            total += 5
        elif isinstance(v, int):
            total += int(v.bit_length() * 0.30103) + 2
        elif isinstance(v, float):
            total += len(repr(v))
        elif isinstance(v, (bytes, bytearray)):
            total += 4 * len(v) + 3
        elif isinstance(v, dict):
            total += 2 + 4 * len(v)
            if total > limit:
                return total
            stack.extend(v.keys())
            stack.extend(v.values())
        elif isinstance(v, (list, tuple, set, frozenset)):
            total += 2 + 2 * len(v)
            if total > limit:
                return total
            stack.extend(v)
        elif not isinstance(v, type) and hasattr(v, "__len__") and hasattr(v, "__iter__"):
            # Anything else sized and iterable -- dict views above all -- is
            # walked like a list: counted as 64, `f"{d.values()}"` built
            # 80 M characters.
            try:
                total += 2 + 2 * len(v)
                if total > limit:
                    return total
                stack.extend(v)
            except Exception:
                total += 64
        else:
            total += 64
        if total > limit:
            return total
    return total


_SCALAR_TYPES = frozenset({float, bool, type(None)})


_NUMBER_TYPES = frozenset({int, float, bool})


_FLAT_SEQUENCES = (list, tuple, set, frozenset,
                   type({}.keys()), type({}.values()))


def estimate_content_size(value, limit):
    """How much an aggregate C call (sum, min, max, set, sorted, ...) has
    to walk, in characters of content -- floats, bools and None count 2
    each: the call does constant work per item for them.

    A flat sequence of one kind is measured at C speed: the Python walk made
    `x / max(nums)` in a loop about 15 times slower than before the guard.
    Only a mixed or nested value, or one the quick bound puts over the
    limit, is walked item by item.
    """
    if isinstance(value, _FLAT_SEQUENCES):
        kinds = set(map(type, value))
        n = len(value)
        if kinds <= _SCALAR_TYPES:
            return 2 * n
        if kinds <= _NUMBER_TYPES:
            largest = max(map(abs, value), default=0)
            if not isinstance(largest, int) or largest.bit_length() <= 64:
                return 2 * n  # machine-size numbers: constant work per item
            quick = n * (int(largest.bit_length() * 0.30103) + 2)
            if quick <= limit:
                return quick
        elif kinds == {str}:
            return sum(map(len, value)) + 2 * n
    return estimate_text_size(value, limit)


def _rss_bytes():
    """This process's resident memory, or None without psutil."""
    if psutil is None:  # pragma: no cover
        return None
    return psutil.Process().memory_info().rss


class OutputLimitExceeded(BaseException):
    """print() went past max_output_length. A BaseException, so a script's
    ``except Exception:`` cannot catch it and print on."""


class MemoryLimitExceeded(BaseException):
    """The process grew by more than the memory fuse during the script.
    Not catchable, like OutputLimitExceeded."""


class FunctionReturn(Exception):
    """Exception used to handle function returns in SafeExecutor."""
    def __init__(self, value):
        self.value = value
        super().__init__()


class LoopBreak(BaseException):
    """A ``break`` on its way to its loop. Not an Exception: a script's ``except Exception:`` must not catch it."""


class LoopContinue(BaseException):
    """A ``continue`` on its way to its loop, like LoopBreak."""


def parse_script(code):
    """The script's syntax tree. ``ast.parse`` accepts a ``break`` or ``continue`` outside a loop and a ``return``
    outside a function (only compiling refuses them); here each is a syntax error with its line, so none ever leaves
    a loop or a function at run time."""
    tree = ast.parse(code)
    todo = [(node, False, False) for node in tree.body]
    while todo:
        node, in_loop, in_def = todo.pop()
        if isinstance(node, (ast.Break, ast.Continue, ast.Return)):
            needs, inside = ("function", in_def) if isinstance(node, ast.Return) else ("loop", in_loop)
            if not inside:
                raise SyntaxError(f"'{type(node).__name__.lower()}' outside {needs}",
                                  ("<unknown>", node.lineno, node.col_offset + 1, None))
        elif isinstance(node, (ast.For, ast.While)):
            todo.extend((child, True, in_def) for child in node.body)
            todo.extend((child, in_loop, in_def) for child in node.orelse)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            todo.extend((child, False, True) for child in node.body)
        elif not isinstance(node, ast.expr):
            todo.extend((child, in_loop, in_def) for child in ast.iter_child_nodes(node))
    return tree
