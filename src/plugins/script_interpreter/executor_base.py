"""The executor's state and its guards: the size and length caps, the AST check, output, the clock and the memory fuse."""

import ast
import math
import re
import time

from .limits import (
    _MAX_CONTENT_CHARS,
    _MAX_INT_BITS,
    _MAX_SORT_LEN,
    _MEMORY_CHECK_SECONDS,
    _MEMORY_FUSE_MB,
    _SEEDED_TYPES,
    MAX_CALL_DEPTH,
    MemoryLimitExceeded,
    OutputLimitExceeded,
    _rss_bytes,
    estimate_content_size,
    estimate_text_size,
)


class ExecutorBase:
    """The executor's state and its guards: the size and length caps, the AST check, output, the clock and the memory fuse."""

    def __init__(self, config):
        self.config = config
        self.allowed_functions = set(config.allowed_functions)
        # Seeded so isinstance() works; SEEDED_TYPE_NAMES is the same set,
        # for anyone who REPORTS variables.
        self.variables = dict(_SEEDED_TYPES)
        self.user_functions = {}  # Store user-defined functions
        self._global_stack = []  # see _enter_frame
        self._module_scope = self.variables
        self._global_seq = 0  # counts writes to globals; _global_written: name -> the count at its last write
        self._global_written = {}
        self.output_buffer = []
        self._output_len = 0  # length of "\n".join(output_buffer), kept running
        self.start_time = None
        self.loop_count = 0
        # Memory fuse: the RSS reader is an attribute so a test can fake it.
        self._read_rss = _rss_bytes
        self._rss_start = None
        self._next_memory_check = 0.0
        self._memory_fuse_bytes = _MEMORY_FUSE_MB * 1024 * 1024
        self._call_depth = 0  # see _enter_call

        # DoS guards for single uninterruptible C-level operations. A `**` or a
        # sequence `*` int runs as ONE C call, so check_timeout() (only evaluated
        # at AST-node boundaries) cannot interrupt it and it can block the
        # interpreter / exhaust memory. We bound the RESULT size before computing
        # it. (resource.setrlimit would be the OS-level alternative but is
        # Unix-only.) Pow is bounded by compute time (~1 MB result is sub-100ms);
        # sequence-multiply by the configured memory budget (worst-case 8 B/elem).
        self._max_pow_result_bits = _MAX_INT_BITS
        # One cap on the length of any text or list an operation builds
        # (`*`, `+`, extend, ljust/center/replace/join, format widths).
        self._max_seq_len = max(1, int(getattr(self.config, "max_memory_mb", 50)) * 1024 * 1024 // 8)

    def _refuse_length(self, what, length):
        if length > self._max_seq_len:
            raise ValueError(
                f"{what} result too large ({length} elements exceeds the "
                f"{self._max_seq_len}-element limit); rejected"
            )

    def _guard_binop_size(self, op, left, right):
        """Reject an operation whose result would be huge, before it runs.

        Raises ValueError (formatted into a clean error result by execute()).
        Covers `**`, and `*`, `//`, `%` on big ints (one C call each, holding
        the GIL), `*`/`+` building a long text or list, and `%` formatting.
        """
        if isinstance(op, ast.Mod) and isinstance(left, str):
            self._guard_percent(left, right)
            return
        if isinstance(op, ast.Pow):
            if (isinstance(left, int) and isinstance(right, int)
                    and right > 0 and left not in (-1, 0, 1)):
                est_bits = (right * math.log2(abs(left)) if right.bit_length() < 64
                            else math.inf)
                if est_bits > self._max_pow_result_bits:
                    raise ValueError(
                        f"'**' result too large (~{est_bits} bits exceeds the "
                        f"{self._max_pow_result_bits}-bit limit); rejected to "
                        f"avoid blocking the interpreter"
                    )
            return
        if (isinstance(op, ast.LShift) and isinstance(left, int) and isinstance(right, int)
                and right > 0 and left.bit_length() + right > _MAX_INT_BITS):
            raise ValueError(
                f"'<<' result too large ({left.bit_length() + right} bits exceeds the "
                f"{_MAX_INT_BITS}-bit limit); rejected to avoid blocking the interpreter"
            )
        if (isinstance(op, (ast.Mult, ast.FloorDiv, ast.Mod))
                and isinstance(left, int) and isinstance(right, int)):
            bits = left.bit_length() + right.bit_length()
            if bits > _MAX_INT_BITS:
                raise ValueError(
                    f"int operands too large ({bits} bits exceeds the "
                    f"{_MAX_INT_BITS}-bit limit); rejected to avoid blocking "
                    f"the interpreter"
                )
            return
        if isinstance(op, ast.Mult):
            seq, n = None, None
            if isinstance(left, (str, bytes, bytearray, list, tuple)) and isinstance(right, int):
                seq, n = left, right
            elif isinstance(right, (str, bytes, bytearray, list, tuple)) and isinstance(left, int):
                seq, n = right, left
            if seq is not None and n > 0:
                self._refuse_length("'*'", len(seq) * n)
        elif isinstance(op, ast.Add):
            if (isinstance(left, (str, list, tuple)) and isinstance(right, (str, list, tuple))):
                self._refuse_length("'+'", len(left) + len(right))

    def _guard_method_size(self, obj, name, args, kwargs):
        """Reject a text or list method whose result would be huge."""
        if isinstance(obj, str) and name in ("ljust", "rjust", "center", "zfill"):
            width = args[0] if args else kwargs.get("width")
            if isinstance(width, int):
                self._refuse_length(f"'{name}'", width)
        elif isinstance(obj, str) and name == "replace" and len(args) >= 2:
            old, new = args[0], args[1]
            if isinstance(old, str) and isinstance(new, str) and len(new) > len(old):
                n = obj.count(old) if old else len(obj) + 1
                if len(args) > 2 and isinstance(args[2], int) and args[2] >= 0:
                    n = min(n, args[2])
                self._refuse_length("'replace'", len(obj) + n * (len(new) - len(old)))
        elif isinstance(obj, str) and name == "join" and args and hasattr(args[0], "__len__"):
            items = args[0]
            chars = len(items) if isinstance(items, str) else sum(
                len(i) for i in items if isinstance(i, str))
            self._refuse_length("'join'", chars + len(obj) * max(len(items) - 1, 0))
        elif isinstance(obj, list) and name == "extend" and args and hasattr(args[0], "__len__"):
            self._refuse_length("'extend'", len(obj) + len(args[0]))
        elif isinstance(obj, list) and name == "sort":
            self._refuse_sort(len(obj))

    def _refuse_sort(self, length):
        """A sort is one C call that holds the GIL: 6.5 million items took
        0.8 s, one million about a tenth of that."""
        if length > _MAX_SORT_LEN:
            raise ValueError(
                f"sort too large ({length} items exceeds the {_MAX_SORT_LEN}-item "
                f"limit); rejected to avoid blocking the interpreter")

    def _guard_text(self, value, extra=0):
        """Reject turning ``value`` into a text longer than the length cap."""
        size = estimate_text_size(value, self._max_seq_len) + extra
        if size > self._max_seq_len:
            raise ValueError(
                f"text result too large (over {self._max_seq_len} characters); rejected")

    def _guard_content(self, value):
        """Reject an aggregate C call (sum, min, max, set, sorted, the
        statistics) over more content than it can walk in milliseconds."""
        if estimate_content_size(value, _MAX_CONTENT_CHARS) > _MAX_CONTENT_CHARS:
            raise ValueError(
                "argument too large for one call (over "
                f"{_MAX_CONTENT_CHARS} characters of content); rejected")

    def _guard_type_call(self, func_name, args):
        """Size guards of the type constructors. ``int``, ``str``, ``set`` and
        ``dict`` are seeded as variables, so a script's call reaches the type
        itself, not safe_builtin_function -- the guards must run on that path."""
        if func_name == "str" and args:
            self._guard_text(args[0])
        elif func_name in ("set", "dict") and args:
            self._guard_content(args[0])
        elif (func_name == "int" and len(args) == 2 and isinstance(args[0], str)
                and isinstance(args[1], int)):
            # Base 10 has CPython's 4300-digit limit; power-of-two bases do
            # not: int("1" * 6_000_000, 2) built a 6M-bit int.
            bits = len(args[0]) * math.log2(args[1] if args[1] >= 2 else 36)
            if bits > _MAX_INT_BITS:
                raise ValueError(
                    f"int() result too large (~{int(bits)} bits exceeds the "
                    f"{_MAX_INT_BITS}-bit limit); rejected")

    def _guard_percent(self, fmt, values):
        """Reject ``fmt % values`` whose widths, precisions or values would
        build a huge text. A ``*`` width is taken from the values, in order."""
        self._guard_text(values, len(fmt))
        args = list(values) if isinstance(values, tuple) else [values]
        i = 0
        for m in re.finditer(r"%(?:\([^)]*\))?[-+ #0]*(\*|\d+)?(?:\.(\*|\d+))?([a-zA-Z%])", fmt):
            if m.group(3) == "%":
                continue
            for field in (m.group(1), m.group(2)):
                if field == "*":
                    n = args[i] if i < len(args) else 0
                    i += 1
                elif field:
                    n = int(field) if len(field) <= 9 else self._max_seq_len + 1
                else:
                    continue
                if isinstance(n, int) and abs(n) > self._max_seq_len:
                    raise ValueError(
                        f"'%' width/precision too large ({n}); rejected")
            i += 1

    def _exception_text(self, error):
        """``str(error)``, unless its arguments would make a huge text."""
        if estimate_text_size(error.args, self._max_seq_len) > self._max_seq_len:
            return f"{type(error).__name__} with a message too large to show"
        return str(error)

    def _guard_format_spec(self, spec):
        """Reject a format spec whose width or precision would build a huge text."""
        for digits in re.findall(r"\d+", str(spec)):
            if len(digits) > 9 or int(digits) > self._max_seq_len:
                raise ValueError(
                    f"format width/precision too large ({digits[:12]}); rejected")

    def safe_print(self, *args):
        """Safe print function that captures output."""
        # Checked BEFORE appending, and not catchable: appended first and
        # raised as a RuntimeError, a script's `except Exception:` kept
        # printing and the buffer kept growing. The size is estimated before
        # str() runs -- str() of a big container is one long C call.
        separator = 1 if self.output_buffer else 0
        remaining = self.config.max_output_length - self._output_len - separator
        estimate = sum(len(a) if isinstance(a, str) else estimate_text_size(a, remaining)
                       for a in args) + max(len(args) - 1, 0)
        # A container's estimate may run a little over its text; twice the
        # remaining room refuses only what is clearly too large, the exact
        # check below does the rest.
        if estimate > 2 * remaining + 64:
            raise OutputLimitExceeded("Output exceeds maximum allowed length")
        output = " ".join(str(arg) for arg in args)
        if len(output) > remaining:
            raise OutputLimitExceeded("Output exceeds maximum allowed length")
        self.output_buffer.append(output)
        self._output_len += separator + len(output)

    def check_timeout(self):
        """Check if execution has timed out -- and the memory fuse."""
        now = time.time()
        if self.start_time and now - self.start_time > self.config.max_execution_time:
            raise TimeoutError(f"Execution exceeded {self.config.max_execution_time} seconds")
        if now >= self._next_memory_check:
            self._next_memory_check = now + _MEMORY_CHECK_SECONDS
            self._check_memory()

    def _check_memory(self):
        rss = self._read_rss()
        if rss is None:
            return
        if self._rss_start is None:
            self._rss_start = rss
        elif rss - self._rss_start > self._memory_fuse_bytes:
            raise MemoryLimitExceeded(
                f"Memory grew by more than {self._memory_fuse_bytes // (1024 * 1024)} MB "
                "during the script; aborted. It is the server process's memory: "
                "scripts running at the same time count too.")

    def check_loop_timeout(self, loop_start_time):
        """Check if a loop has timed out."""
        if time.time() - loop_start_time > self.config.loop_timeout_seconds:
            raise TimeoutError(f"Loop exceeded {self.config.loop_timeout_seconds} seconds")

    def _enter_call(self, what):
        """One more call of the script's own function or lambda; refused past MAX_CALL_DEPTH. _leave_call ends it."""
        if self._call_depth >= MAX_CALL_DEPTH:
            raise RuntimeError(f"{what}: more than {MAX_CALL_DEPTH} calls deep. A recursion that does not end, "
                               "or one deeper than the sandbox allows: write it as a loop.")
        self._call_depth += 1

    def _leave_call(self):
        self._call_depth -= 1

    def reset(self):
        """Reset the executor state."""
        self._call_depth = 0
        self.variables.clear()
        # Re-add built-in types after clearing
        self.variables.update({
            'int': int,
            'str': str,
            'float': float,
            'bool': bool,
            'list': list,
            'dict': dict,
            'tuple': tuple,
            'set': set,
        })
        self.user_functions.clear()
        self._global_stack = []
        self._module_scope = self.variables
        self._global_seq = 0
        self._global_written = {}
        self.output_buffer.clear()
        self._output_len = 0
        self.start_time = None

    def validate_ast_security(self, node):
        """Recursively validate that an AST node doesn't contain dangerous operations."""
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
                if func_name in ['__import__', 'eval', 'exec', 'compile', 'open', 'input']:
                    raise RuntimeError(f"Function '{func_name}' is not allowed in this context")
        elif isinstance(node, ast.Name):
            if node.id in ['__builtins__', '__import__', '__name__', '__file__']:
                if node.id == '__name__':
                    raise RuntimeError(f"Variable '{node.id}' is not allowed. Instead of 'if __name__ == \"__main__\":', call your functions directly at the module level.")
                else:
                    raise RuntimeError(f"Access to '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in ['__builtins__', 'sys', 'os']:
                raise RuntimeError(f"Access to '{node.value.id}.{node.attr}' is not allowed")
        
        # Recursively check child nodes
        for child in ast.iter_child_nodes(node):
            self.validate_ast_security(child)

    def execute_ast_node(self, node):
        """Run one statement. The statements layer defines it; the expressions layer calls it to run the
        body of a function the script defined."""
        raise NotImplementedError
