"""The whitelisted builtins a script may call, grouped by kind."""

import builtins
import math

from .executor_base import ExecutorBase
from .limits import (
    _MAX_POWMOD_BITS,
    _MAX_ROUND_DIGITS,
)


class BuiltinCalls(ExecutorBase):
    """The whitelisted builtins a script may call, grouped by kind."""

    def safe_builtin_function(self, func_name, args, kwargs=None):
        """Execute allowed builtin functions safely."""
        if kwargs is None:
            kwargs = {}
        if func_name not in self.allowed_functions:
            raise RuntimeError(f"Function '{func_name}' is not allowed")
        call = self._BUILTIN_CALLS.get(func_name)
        if call is None:
            raise RuntimeError(f"Function '{func_name}' not implemented")
        return call(self, func_name, args, kwargs)

    def _call_statistics(self, func_name, args, kwargs):
        """mean, median, mode, stdev."""
        # Statistics functions
        if func_name == "mean":
            if len(args) != 1:
                raise ValueError("mean() takes exactly one argument")
            values = args[0]
            self._guard_content(values)
            if not values:
                raise ValueError("mean() requires non-empty sequence")
            return sum(values) / len(values)
        elif func_name == "median":
            if len(args) != 1:
                raise ValueError("median() takes exactly one argument")
            if hasattr(args[0], "__len__"):
                self._refuse_sort(len(args[0]))
            self._guard_content(args[0])
            values = sorted(args[0])
            n = len(values)
            if n == 0:
                raise ValueError("median() requires non-empty sequence")
            if n % 2 == 1:
                return values[n // 2]
            else:
                return (values[n // 2 - 1] + values[n // 2]) / 2
        elif func_name == "mode":
            if len(args) != 1:
                raise ValueError("mode() takes exactly one argument")
            values = args[0]
            self._guard_content(values)
            if not values:
                raise ValueError("mode() requires non-empty sequence")
            counts = {}
            for value in values:
                counts[value] = counts.get(value, 0) + 1
            max_count = max(counts.values())
            modes = [k for k, v in counts.items() if v == max_count]
            return modes[0]
        elif func_name == "stdev":
            if len(args) != 1:
                raise ValueError("stdev() takes exactly one argument")
            values = args[0]
            self._guard_content(values)
            if len(values) < 2:
                raise ValueError("stdev() requires at least 2 values")
            mean_val = sum(values) / len(values)
            variance = sum((x - mean_val) ** 2 for x in values) / (len(values) - 1)
            return variance ** 0.5

    def _call_print(self, func_name, args, kwargs):
        """print."""
        # Regular builtins
        if func_name == "print":
            self.safe_print(*args)
            return None

    def _call_aggregates(self, func_name, args, kwargs):
        """min, max, sum, len, any, all."""
        if func_name in ("min", "max"):
            # key= (a lambda) and default= pass through; they were dropped,
            # so max(rows, key=...) failed.
            extra = {k: kwargs[k] for k in ("key", "default") if k in kwargs}
            if len(args) == 1:
                self._guard_content(args[0])
                return getattr(builtins, func_name)(args[0], **extra)
            self._guard_content(args)
            return getattr(builtins, func_name)(args, **extra)
        elif func_name == "sum":
            self._guard_content(args[0] if args else args)
            if len(args) == 1:
                return sum(args[0])
            elif len(args) == 2:
                # A list or text start makes sum() a quadratic concatenation
                # of everything in one C call.
                if not isinstance(args[1], (int, float)):
                    raise ValueError("sum() adds numbers; use extend() for lists "
                                     "or join() for text")
                return sum(args[0], args[1])
            else:
                return sum(args[0])
        elif func_name == "len":
            return len(args[0])
        elif func_name in ("any", "all"):
            return getattr(builtins, func_name)(*args, **kwargs)

    def _call_collections(self, func_name, args, kwargs):
        """range, list, tuple, dict, set, enumerate, zip."""
        if func_name == "range":
            # Prevent huge ranges
            try:
                if len(args) == 1 and isinstance(args[0], int):
                    length = args[0]
                elif len(args) == 2 and all(isinstance(a, int) for a in args):
                    length = max(0, args[1] - args[0])
                elif len(args) == 3 and all(isinstance(a, int) for a in args):
                    start, stop, step = args
                    if step == 0:
                        raise ValueError("range() step argument cannot be zero")
                    length = max(0, (stop - start + (step - 1)) // step)
                else:
                    raise ValueError("Dynamic range() arguments not allowed")
                    
                if length > self.config.max_loop_iterations:
                    raise ValueError(f"range() too large: size {length} exceeds maximum {self.config.max_loop_iterations}")
                    
                return list(range(*args))
            except Exception as e:
                raise ValueError(f"Error evaluating range(): {e}")
        elif func_name == "list":
            if len(args) == 0:
                return []
            elif len(args) == 1:
                return list(args[0])
            else:
                raise ValueError("list() takes at most 1 argument")
        elif func_name == "tuple":
            if len(args) == 0:
                return ()
            elif len(args) == 1:
                return tuple(args[0])
            else:
                raise ValueError("tuple() takes at most 1 argument")
        elif func_name == "dict":
            if len(args) == 0:
                return {}
            elif len(args) == 1:
                return dict(args[0])
            else:
                raise ValueError("dict() takes at most 1 argument")
        elif func_name == "set":
            if len(args) == 0:
                return set()
            elif len(args) == 1:
                self._guard_type_call("set", args)
                return set(args[0])
            else:
                raise ValueError("set() takes at most 1 argument")
        elif func_name == "enumerate":
            if len(args) == 1:
                # enumerate(iterable) - start from 0
                iterable = args[0]
                return [(i, value) for i, value in enumerate(iterable)]
            elif len(args) == 2:
                # enumerate(iterable, start) - start from given value
                iterable, start = args
                if not isinstance(start, int):
                    raise TypeError("enumerate() start must be an integer")
                return [(i, value) for i, value in enumerate(iterable, start)]
            else:
                raise ValueError("enumerate() takes 1 or 2 arguments")
        elif func_name == "zip":
            # zip(*[big] * 1000) would build rows of 1000 from every item in one C call
            if all(hasattr(a, "__len__") for a in args):
                self._refuse_length("zip()", min(map(len, args), default=0) * len(args))
            return list(zip(*args, **kwargs))

    def _call_conversions(self, func_name, args, kwargs):
        """round, abs, int, float, str, bool, sorted, format, hex, bin, oct, chr, ord."""
        if func_name in ["round", "abs", "int", "float", "str", "bool", "sorted"]:
            if func_name == "sorted" and args and hasattr(args[0], "__len__"):
                self._refuse_sort(len(args[0]))
                self._guard_content(args[0])
            elif func_name in ("str", "int"):
                self._guard_type_call(func_name, args)
            elif (func_name == "round" and len(args) == 2 and isinstance(args[0], int)
                    and isinstance(args[1], int) and args[1] < -_MAX_ROUND_DIGITS):
                # CPython computes 10**-ndigits for an int: round(1, -10**7)
                # stood the event loop still for 5.75 s.
                raise ValueError(
                    f"round() ndigits too small ({args[1]}); rejected to avoid "
                    f"blocking the interpreter")
            return getattr(builtins, func_name)(*args, **kwargs)
        # String/number formatting functions
        elif func_name == "format":
            if len(args) < 1 or len(args) > 2:
                raise ValueError("format() takes 1 or 2 arguments")
            self._guard_text(args[0])
            if len(args) == 1:
                return format(args[0])
            else:
                self._guard_format_spec(args[1])
                return format(args[0], args[1])
        elif func_name == "hex":
            if len(args) != 1:
                raise ValueError("hex() takes exactly one argument")
            return hex(args[0])
        elif func_name == "bin":
            if len(args) != 1:
                raise ValueError("bin() takes exactly one argument")
            return bin(args[0])
        elif func_name == "oct":
            if len(args) != 1:
                raise ValueError("oct() takes exactly one argument")
            return oct(args[0])
        elif func_name == "chr":
            if len(args) != 1:
                raise ValueError("chr() takes exactly one argument")
            return chr(args[0])
        elif func_name == "ord":
            if len(args) != 1:
                raise ValueError("ord() takes exactly one argument")
            return ord(args[0])

    def _call_errors_and_types(self, func_name, args, kwargs):
        """ValueError, RuntimeError, TypeError, type, isinstance."""
        # Exception constructors
        if func_name == "ValueError":
            if len(args) == 0:
                return ValueError()
            elif len(args) == 1:
                return ValueError(args[0])
            else:
                return ValueError(*args)
        elif func_name == "RuntimeError":
            if len(args) == 0:
                return RuntimeError()
            elif len(args) == 1:
                return RuntimeError(args[0])
            else:
                return RuntimeError(*args)
        elif func_name == "TypeError":
            if len(args) == 0:
                return TypeError()
            elif len(args) == 1:
                return TypeError(args[0])
            else:
                return TypeError(*args)
        elif func_name == "type":
            if len(args) == 1:
                return type(args[0])
            else:
                raise ValueError("type() takes exactly 1 argument")
        elif func_name == "isinstance":
            if len(args) == 2:
                obj, class_or_tuple = args
                return isinstance(obj, class_or_tuple)
            else:
                raise ValueError("isinstance() takes exactly 2 arguments")

    def _call_math(self, func_name, args, kwargs):
        """pi, e, sqrt, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, log, log10, exp, floor, ceil, pow, degrees, radians."""
        # Math constants
        if func_name == "pi":
            if len(args) != 0:
                raise ValueError("pi() takes no arguments")
            return math.pi
        elif func_name == "e":
            if len(args) != 0:
                raise ValueError("e() takes no arguments")
            return math.e
        # Math functions (single argument)
        elif func_name == "sqrt":
            if len(args) != 1:
                raise ValueError("sqrt() takes exactly one argument")
            return math.sqrt(args[0])
        elif func_name == "sin":
            if len(args) != 1:
                raise ValueError("sin() takes exactly one argument")
            return math.sin(args[0])
        elif func_name == "cos":
            if len(args) != 1:
                raise ValueError("cos() takes exactly one argument")
            return math.cos(args[0])
        elif func_name == "tan":
            if len(args) != 1:
                raise ValueError("tan() takes exactly one argument")
            return math.tan(args[0])
        elif func_name == "asin":
            if len(args) != 1:
                raise ValueError("asin() takes exactly one argument")
            return math.asin(args[0])
        elif func_name == "acos":
            if len(args) != 1:
                raise ValueError("acos() takes exactly one argument")
            return math.acos(args[0])
        elif func_name == "atan":
            if len(args) != 1:
                raise ValueError("atan() takes exactly one argument")
            return math.atan(args[0])
        elif func_name == "sinh":
            if len(args) != 1:
                raise ValueError("sinh() takes exactly one argument")
            return math.sinh(args[0])
        elif func_name == "cosh":
            if len(args) != 1:
                raise ValueError("cosh() takes exactly one argument")
            return math.cosh(args[0])
        elif func_name == "tanh":
            if len(args) != 1:
                raise ValueError("tanh() takes exactly one argument")
            return math.tanh(args[0])
        elif func_name == "log":
            if len(args) == 1:
                return math.log(args[0])
            elif len(args) == 2:
                return math.log(args[0], args[1])
            else:
                raise ValueError("log() takes 1 or 2 arguments")
        elif func_name == "log10":
            if len(args) != 1:
                raise ValueError("log10() takes exactly one argument")
            return math.log10(args[0])
        elif func_name == "exp":
            if len(args) != 1:
                raise ValueError("exp() takes exactly one argument")
            return math.exp(args[0])
        elif func_name == "floor":
            if len(args) != 1:
                raise ValueError("floor() takes exactly one argument")
            return math.floor(args[0])
        elif func_name == "ceil":
            if len(args) != 1:
                raise ValueError("ceil() takes exactly one argument")
            return math.ceil(args[0])
        elif func_name == "pow":
            if len(args) == 2:
                return math.pow(args[0], args[1])
            elif len(args) == 3:
                # pow(base, exp, mod) - Python builtin version; one C call.
                if any(isinstance(a, int) and abs(a).bit_length() > _MAX_POWMOD_BITS
                       for a in args[1:]):
                    raise ValueError(
                        f"pow() exponent or modulus too large (over "
                        f"{_MAX_POWMOD_BITS} bits); rejected to avoid blocking "
                        f"the interpreter")
                return pow(args[0], args[1], args[2])
            else:
                raise ValueError("pow() takes 2 or 3 arguments")
        elif func_name == "degrees":
            if len(args) != 1:
                raise ValueError("degrees() takes exactly one argument")
            return math.degrees(args[0])
        elif func_name == "radians":
            if len(args) != 1:
                raise ValueError("radians() takes exactly one argument")
            return math.radians(args[0])

    _BUILTIN_CALLS = (
        dict.fromkeys(("mean", "median", "mode", "stdev"), _call_statistics) |
        dict.fromkeys(("print",), _call_print) |
        dict.fromkeys(("min", "max", "sum", "len", "any", "all"), _call_aggregates) |
        dict.fromkeys(("range", "list", "tuple", "dict", "set", "enumerate", "zip"), _call_collections) |
        dict.fromkeys(("round", "abs", "int", "float", "str", "bool", "sorted", "format", "hex", "bin", "oct", "chr", "ord"), _call_conversions) |
        dict.fromkeys(("ValueError", "RuntimeError", "TypeError", "type", "isinstance"), _call_errors_and_types) |
        dict.fromkeys(("pi", "e", "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "log", "log10", "exp", "floor", "ceil", "pow", "degrees", "radians"), _call_math)
    )
