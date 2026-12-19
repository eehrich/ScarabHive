"""Expressions: one method per node type, assignment targets, comprehensions and calls of the script's own functions."""

import ast
import inspect

from .builtin_calls import BuiltinCalls
from .errors import UnsupportedFeatureError
from .limits import (
    _BINOPS,
    _GROWING_STR_METHODS,
    _GUARDED_LIST_METHODS,
    _SEEDED_BY_TYPE,
    FunctionReturn,
)


class Expressions(BuiltinCalls):
    """Expressions: one method per node type, assignment targets, comprehensions and calls of the script's own functions."""

    @staticmethod
    def _check_variable_name(var_name):
        """A name a script may bind: '_' alone as a throwaway, no other leading underscore, no builtin hook."""
        if (var_name.startswith('_') and var_name != '_') or var_name in ['__builtins__', '__import__', 'eval', 'exec']:
            raise RuntimeError(f"Variable name '{var_name}' is not allowed")

    def assign_target(self, target, value):
        """Assign a value to a potentially complex target (supports unpacking)"""
        if isinstance(target, ast.Name):
            # Simple variable assignment with security check
            var_name = target.id
            self._check_variable_name(var_name)
            self.variables[var_name] = value
            
        elif isinstance(target, (ast.Tuple, ast.List)):
            # Sequence unpacking (with optional starred expression)
            if not hasattr(value, '__iter__') or isinstance(value, (str, bytes)):
                raise RuntimeError(f"Cannot unpack non-sequence {type(value).__name__}")
            
            value_list = list(value)
            
            # Check if there's a starred expression
            starred_index = None
            for i, elt in enumerate(target.elts):
                if isinstance(elt, ast.Starred):
                    if starred_index is not None:
                        raise RuntimeError("Multiple starred expressions in assignment")
                    starred_index = i
            
            if starred_index is not None:
                # Handle starred unpacking: a, *b, c = [1, 2, 3, 4, 5]
                num_regular = len(target.elts) - 1  # All except the starred one
                if len(value_list) < num_regular:
                    raise RuntimeError(f"Not enough values to unpack (expected at least {num_regular}, got {len(value_list)})")
                
                # Assign values before starred
                for i in range(starred_index):
                    self.assign_target(target.elts[i], value_list[i])
                
                # Assign starred portion (middle values)
                starred_count = len(value_list) - num_regular
                starred_values = value_list[starred_index:starred_index + starred_count]
                starred_target = target.elts[starred_index].value  # ast.Starred has a .value attribute
                self.assign_target(starred_target, starred_values)
                
                # Assign values after starred  
                for i in range(starred_index + 1, len(target.elts)):
                    value_index = len(value_list) - (len(target.elts) - i)
                    self.assign_target(target.elts[i], value_list[value_index])
                
            else:
                # Regular unpacking without stars
                if len(target.elts) != len(value_list):
                    raise RuntimeError(f"Too many values to unpack (expected {len(target.elts)}, got {len(value_list)})")
                
                for target_elt, val in zip(target.elts, value_list):
                    # Recursively handle nested unpacking
                    self.assign_target(target_elt, val)
                    
        elif isinstance(target, ast.Subscript):
            # Subscript assignment: obj[key] = value
            obj = self.eval_expression(target.value)
            key = self.eval_expression(target.slice)
            
            if isinstance(obj, dict):
                obj[key] = value
            elif isinstance(obj, list):
                if isinstance(key, int):
                    obj[key] = value
                else:
                    raise RuntimeError("List indices must be integers")
            else:
                raise RuntimeError(f"Subscript assignment not supported for {type(obj).__name__}")
        else:
            raise RuntimeError(f"Unsupported assignment target: {ast.dump(target)}")

    def _comprehend(self, generators, emit):
        """Run a comprehension's generators, the first outermost, and call *emit* for each element they let through.
        Each generator's targets get back what they named before, also when the loop raises."""
        if not generators:
            emit()
            return
        gen, remaining = generators[0], generators[1:]
        iterable = self.eval_expression(gen.iter)
        if isinstance(gen.target, ast.Name):
            target_names = [gen.target.id]
        elif isinstance(gen.target, (ast.Tuple, ast.List)):
            target_names = []
            for elt in gen.target.elts:
                if not isinstance(elt, ast.Name):
                    raise RuntimeError("Complex unpacking targets not supported in comprehensions")
                target_names.append(elt.id)
        else:
            raise RuntimeError("Unsupported comprehension target")
        saved_vars = {name: self.variables[name] for name in target_names if name in self.variables}
        mark = self._global_seq
        try:
            for item in iterable:
                self.check_timeout()
                self.assign_target(gen.target, item)
                if all(self.eval_expression(condition) for condition in gen.ifs):
                    self._comprehend(remaining, emit)
        finally:
            self._restore_loop_vars(target_names, saved_vars, mark)

    def eval_expression(self, node):
        """Evaluate an expression node safely."""
        self.check_timeout()
        handler = self._EXPRESSIONS.get(type(node))
        if handler is None:
            # Answered as an unsupported_feature error
            raise UnsupportedFeatureError(f"Unsupported expression type: {type(node).__name__}")
        return handler(self, node)

    def _eval_constant(self, node):
        return node.value

    def _eval_name(self, node):
        if node.id in ['__name__', '__file__', '__builtins__', '__import__']:
            if node.id == '__name__':
                raise RuntimeError(f"Variable '{node.id}' is not allowed. Instead of 'if __name__ == \"__main__\":', call your functions directly at the module level.")
            else:
                raise RuntimeError(f"Access to '{node.id}' is not allowed")

        if node.id in self.variables:
            return self.variables[node.id]
        else:
            raise NameError(f"Name '{node.id}' is not defined")

    def _eval_list(self, node):
        return [self.eval_expression(elem) for elem in node.elts]

    def _eval_tuple(self, node):
        return tuple(self.eval_expression(elem) for elem in node.elts)

    def _eval_dict(self, node):
        return {
            self.eval_expression(key): self.eval_expression(value)
            for key, value in zip(node.keys, node.values)
        }

    def _eval_bin_op(self, node):
        left = self.eval_expression(node.left)
        right = self.eval_expression(node.right)
        binop = _BINOPS.get(type(node.op))
        if binop is None:
            raise RuntimeError(f"Unsupported binary operator: {type(node.op).__name__}")
        self._guard_binop_size(node.op, left, right)
        return binop(left, right)

    def _eval_unary_op(self, node):
        operand = self.eval_expression(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +operand
        elif isinstance(node.op, ast.USub):
            return -operand
        elif isinstance(node.op, ast.Not):
            return not operand
        elif isinstance(node.op, ast.Invert):
            return ~operand
        else:
            raise RuntimeError(f"Unsupported unary operator: {type(node.op).__name__}")

    def _eval_bool_op(self, node):
        if isinstance(node.op, ast.And):
            value = True
            for operand in node.values:
                value = self.eval_expression(operand)
                if not value:
                    return value
            return value
        else:  # ast.Or
            value = False
            for operand in node.values:
                value = self.eval_expression(operand)
                if value:
                    return value
            return value

    def _eval_compare(self, node):
        left = self.eval_expression(node.left)
        for op, comparator in zip(node.ops, node.comparators):
            right = self.eval_expression(comparator)

            if isinstance(op, ast.Eq):
                result = left == right
            elif isinstance(op, ast.NotEq):
                result = left != right
            elif isinstance(op, ast.Lt):
                result = left < right
            elif isinstance(op, ast.LtE):
                result = left <= right
            elif isinstance(op, ast.Gt):
                result = left > right
            elif isinstance(op, ast.GtE):
                result = left >= right
            elif isinstance(op, ast.Is):
                result = left is right
            elif isinstance(op, ast.IsNot):
                result = left is not right
            elif isinstance(op, ast.In):
                result = left in right
            elif isinstance(op, ast.NotIn):
                result = left not in right
            else:
                raise RuntimeError(f"Unsupported comparison operator: {type(op).__name__}")

            if not result:
                return False
            left = right
        return True

    def _eval_call(self, node):
        if isinstance(node.func, ast.Attribute):
            obj = self.eval_expression(node.func.value)
            method_name = node.func.attr
            args, kwargs = self._call_arguments(node)
            self._guard_method_size(obj, method_name, args, kwargs)

            # Allow safe list methods
            if isinstance(obj, list) and method_name in [
                "append", "extend", "insert", "remove", "pop", "clear", "count", "index",
                "reverse", "sort", "copy"
            ]:
                result = getattr(obj, method_name)(*args, **kwargs)
                return result
            # Allow safe string methods  
            elif isinstance(obj, str) and method_name in [
                "upper", "lower", "strip", "lstrip", "rstrip", "replace", "split", "join",
                "find", "rfind", "index", "rindex", "startswith", "endswith", "count",
                "isalpha", "isdigit", "isalnum", "isspace", "islower", "isupper",
                "capitalize", "title", "swapcase", "center", "ljust", "rjust", "zfill",
                "partition", "rpartition", "splitlines", "casefold"
            ]:
                return getattr(obj, method_name)(*args, **kwargs)
            # Allow safe dict methods
            elif isinstance(obj, dict) and method_name in [
                "items", "keys", "values", "get", "pop", "clear", "update", 
                "setdefault", "popitem", "copy"
            ]:
                return getattr(obj, method_name)(*args, **kwargs)
            # Allow safe set methods
            elif isinstance(obj, set) and method_name in [
                "add", "remove", "discard", "pop", "clear", "copy", "update",
                "union", "intersection", "difference", "symmetric_difference",
                "issubset", "issuperset", "isdisjoint"
            ]:
                return getattr(obj, method_name)(*args, **kwargs)
            else:
                raise RuntimeError(f"Method '{method_name}' not allowed on {type(obj).__name__}")

        # Handle regular function calls
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        if not func_name:
            raise RuntimeError("Only simple function calls are supported")

        args, kwargs = self._call_arguments(node)

        # Check if it's a user-defined function
        if func_name in self.user_functions:
            return self.call_user_function(func_name, args, kwargs)
        # Check if it's a lambda or callable variable
        elif func_name in self.variables:
            func_obj = self.variables[func_name]
            seeded = _SEEDED_BY_TYPE.get(func_obj) if isinstance(func_obj, type) else None
            if seeded is not None:
                self._guard_type_call(seeded, args)
            elif isinstance(func_obj, type) and not issubclass(func_obj, BaseException):
                # type(type(1)) is `type` itself: called, it makes classes, whose methods (a __len__ that
                # lies) the size guards and checks here would trust.
                raise RuntimeError(f"'{func_name}' is the type {func_obj.__name__}, which cannot be called here")
            if callable(func_obj):
                return func_obj(*args, **kwargs)
            else:
                raise RuntimeError(f"'{func_name}' object is not callable")
        else:
            return self.safe_builtin_function(func_name, args, kwargs)

    def _eval_if_exp(self, node):
        condition = self.eval_expression(node.test)
        if condition:
            return self.eval_expression(node.body)
        else:
            return self.eval_expression(node.orelse)

    def _eval_subscript(self, node):
        value = self.eval_expression(node.value)
        if isinstance(node.slice, ast.Slice):
            lower = self.eval_expression(node.slice.lower) if node.slice.lower else None
            upper = self.eval_expression(node.slice.upper) if node.slice.upper else None
            step = self.eval_expression(node.slice.step) if node.slice.step else None
            return value[slice(lower, upper, step)]
        slice_value = self.eval_expression(node.slice)
        return value[slice_value]

    def _eval_joined_str(self, node):
        result_parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                # String literal part
                result_parts.append(str(value.value))
            elif isinstance(value, ast.FormattedValue):
                # Formatted expression part like {name} or {x:.2f}
                expr_value = self.eval_expression(value.value)
                self._guard_text(expr_value)

                # Handle format specification if present
                if value.format_spec:
                    format_spec = self.eval_expression(value.format_spec)
                    if isinstance(format_spec, ast.JoinedStr):
                        # Nested f-string in format spec - evaluate it
                        format_spec = self.eval_expression(format_spec)
                    self._guard_format_spec(format_spec)
                    try:
                        formatted = format(expr_value, str(format_spec))
                    except (ValueError, TypeError) as e:
                        raise RuntimeError(f"Invalid format specification: {e}")
                else:
                    formatted = str(expr_value)

                result_parts.append(formatted)
            else:
                raise RuntimeError(f"Unsupported f-string component: {type(value).__name__}")

        return ''.join(result_parts)

    def _eval_list_comp(self, node):
        result = []
        self._comprehend(node.generators, lambda: result.append(self.eval_expression(node.elt)))
        return result

    def _eval_dict_comp(self, node):
        result = {}

        def add_pair():
            key = self.eval_expression(node.key)
            result[key] = self.eval_expression(node.value)
        self._comprehend(node.generators, add_pair)
        return result

    def _eval_set(self, node):
        elements = [self.eval_expression(elem) for elem in node.elts]
        return set(elements)

    def _eval_set_comp(self, node):
        result = set()
        self._comprehend(node.generators, lambda: result.add(self.eval_expression(node.elt)))
        return result

    def _eval_generator_exp(self, node):
        result = []
        self._comprehend(node.generators, lambda: result.append(self.eval_expression(node.elt)))
        return result

    def _eval_lambda(self, node):
        param_names = [arg.arg for arg in node.args.args]

        # Validate lambda body for security before creating the function
        self.validate_ast_security(node.body)

        # Store lambda as a callable object
        class LambdaFunction:
            def __init__(self, executor, param_names, body):
                self.executor = executor
                self.param_names = param_names
                self.body = body

            def __call__(self, *args):
                if len(args) != len(self.param_names):
                    raise RuntimeError(f"Lambda takes {len(self.param_names)} arguments but {len(args)} were given")

                self.executor._enter_call("lambda")
                try:
                    # Save current state
                    saved_vars = self.executor._enter_frame(frozenset())  # a frame without globals of its own
                    try:
                        # Set parameters
                        for param_name, arg_value in zip(self.param_names, args):
                            self.executor.variables[param_name] = arg_value

                        # Evaluate body expression
                        return self.executor.eval_expression(self.body)

                    finally:
                        # Restore state
                        self.executor._leave_frame(frozenset(), saved_vars)
                finally:
                    self.executor._leave_call()

        return LambdaFunction(self, param_names, node.body)

    def _eval_attribute(self, node):
        obj = self.eval_expression(node.value)
        attr_name = node.attr

        # A method taken as a value (`f = s.ljust`) is size-guarded when
        # called, like a direct method call.
        if ((isinstance(obj, str) and attr_name in _GROWING_STR_METHODS)
                or (isinstance(obj, list) and attr_name in _GUARDED_LIST_METHODS)):
            def guarded(*args, **kwargs):
                self._guard_method_size(obj, attr_name, args, kwargs)
                return getattr(obj, attr_name)(*args, **kwargs)
            return guarded

        # Safe attribute access for common types
        if isinstance(obj, dict):
            if attr_name == "items":
                return lambda: obj.items()
            elif attr_name == "keys":
                return lambda: obj.keys()
            elif attr_name == "values":
                return lambda: obj.values()
            elif attr_name == "get":
                return lambda key, default=None: obj.get(key, default)
            elif attr_name == "pop":
                return lambda key, default=None: obj.pop(key, default) if default is not None else obj.pop(key)
            elif attr_name == "popitem":
                return lambda: obj.popitem()
            elif attr_name == "clear":
                return lambda: obj.clear()
            elif attr_name == "copy":
                return lambda: obj.copy()
            elif attr_name == "update":
                return lambda other: obj.update(other)
            elif attr_name == "setdefault":
                return lambda key, default=None: obj.setdefault(key, default)
            else:
                raise RuntimeError(f"Method '{attr_name}' not allowed on dict")
        elif isinstance(obj, list):
            if attr_name == "append":
                return lambda item: obj.append(item)
            elif attr_name == "extend":
                return lambda items: obj.extend(items)
            elif attr_name == "insert":
                return lambda index, item: obj.insert(index, item)
            elif attr_name == "pop":
                return lambda index=-1: obj.pop(index)
            elif attr_name == "remove":
                return lambda value: obj.remove(value)
            elif attr_name == "clear":
                return lambda: obj.clear()
            elif attr_name == "copy":
                return lambda: obj.copy()
            elif attr_name == "count":
                return lambda value: obj.count(value)
            elif attr_name == "index":
                return lambda value, start=0, stop=None: obj.index(value, start, stop) if stop is not None else obj.index(value, start)
            elif attr_name == "reverse":
                return lambda: obj.reverse()
            elif attr_name == "sort":
                return lambda key=None, reverse=False: obj.sort(key=key, reverse=reverse)
            else:
                raise RuntimeError(f"Method '{attr_name}' not allowed on list")
        elif isinstance(obj, str):
            if attr_name == "split":
                return lambda sep=None, maxsplit=-1: obj.split(sep, maxsplit) if maxsplit != -1 else obj.split(sep)
            elif attr_name == "join":
                return lambda items: obj.join(items)
            elif attr_name == "upper":
                return lambda: obj.upper()
            elif attr_name == "lower":
                return lambda: obj.lower()
            elif attr_name == "strip":
                return lambda chars=None: obj.strip(chars)
            elif attr_name == "lstrip":
                return lambda chars=None: obj.lstrip(chars)
            elif attr_name == "rstrip":
                return lambda chars=None: obj.rstrip(chars)
            elif attr_name == "replace":
                return lambda old, new, count=-1: obj.replace(old, new, count) if count != -1 else obj.replace(old, new)
            elif attr_name == "find":
                return lambda sub, start=0, end=None: obj.find(sub, start, end) if end is not None else obj.find(sub, start)
            elif attr_name == "rfind":
                return lambda sub, start=0, end=None: obj.rfind(sub, start, end) if end is not None else obj.rfind(sub, start)
            elif attr_name == "index":
                return lambda sub, start=0, end=None: obj.index(sub, start, end) if end is not None else obj.index(sub, start)
            elif attr_name == "rindex":
                return lambda sub, start=0, end=None: obj.rindex(sub, start, end) if end is not None else obj.rindex(sub, start)
            elif attr_name == "count":
                return lambda sub, start=0, end=None: obj.count(sub, start, end) if end is not None else obj.count(sub, start)
            elif attr_name == "startswith":
                return lambda prefix, start=0, end=None: obj.startswith(prefix, start, end) if end is not None else obj.startswith(prefix, start)
            elif attr_name == "endswith":
                return lambda suffix, start=0, end=None: obj.endswith(suffix, start, end) if end is not None else obj.endswith(suffix, start)
            elif attr_name == "isalpha":
                return lambda: obj.isalpha()
            elif attr_name == "isdigit":
                return lambda: obj.isdigit()
            elif attr_name == "isalnum":
                return lambda: obj.isalnum()
            elif attr_name == "isspace":
                return lambda: obj.isspace()
            elif attr_name == "isupper":
                return lambda: obj.isupper()
            elif attr_name == "islower":
                return lambda: obj.islower()
            elif attr_name == "title":
                return lambda: obj.title()
            elif attr_name == "capitalize":
                return lambda: obj.capitalize()
            elif attr_name == "swapcase":
                return lambda: obj.swapcase()
            elif attr_name == "center":
                return lambda width, fillchar=" ": obj.center(width, fillchar)
            elif attr_name == "ljust":
                return lambda width, fillchar=" ": obj.ljust(width, fillchar)
            elif attr_name == "rjust":
                return lambda width, fillchar=" ": obj.rjust(width, fillchar)
            elif attr_name == "zfill":
                return lambda width: obj.zfill(width)
            else:
                raise RuntimeError(f"Method '{attr_name}' not allowed on str")
        elif isinstance(obj, set):
            if attr_name == "add":
                return lambda item: obj.add(item)
            elif attr_name == "remove":
                return lambda item: obj.remove(item)
            elif attr_name == "discard":
                return lambda item: obj.discard(item)
            elif attr_name == "pop":
                return lambda: obj.pop()
            elif attr_name == "clear":
                return lambda: obj.clear()
            elif attr_name == "copy":
                return lambda: obj.copy()
            elif attr_name == "union":
                return lambda other: obj.union(other)
            elif attr_name == "intersection":
                return lambda other: obj.intersection(other)
            elif attr_name == "difference":
                return lambda other: obj.difference(other)
            elif attr_name == "symmetric_difference":
                return lambda other: obj.symmetric_difference(other)
            elif attr_name == "update":
                return lambda other: obj.update(other)
            elif attr_name == "intersection_update":
                return lambda other: obj.intersection_update(other)
            elif attr_name == "difference_update":
                return lambda other: obj.difference_update(other)
            elif attr_name == "symmetric_difference_update":
                return lambda other: obj.symmetric_difference_update(other)
            elif attr_name == "issubset":
                return lambda other: obj.issubset(other)
            elif attr_name == "issuperset":
                return lambda other: obj.issuperset(other)
            elif attr_name == "isdisjoint":
                return lambda other: obj.isdisjoint(other)
            else:
                raise RuntimeError(f"Method '{attr_name}' not allowed on set")
        elif isinstance(obj, type):
            # Allow access to common type attributes
            if attr_name == "__name__":
                return obj.__name__
            else:
                raise RuntimeError(f"Attribute '{attr_name}' not allowed on type")
        else:
            raise RuntimeError(f"Attribute access not allowed on {type(obj).__name__}")

    def _call_arguments(self, node: ast.Call) -> tuple:
        """The positional and keyword arguments of a call, with f(*seq) and f(**mapping) unpacked."""
        args: list = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                value = self.eval_expression(arg.value)
                # a list or tuple only: they are built under the sandbox's size limits, a range(10**9) is not
                if not isinstance(value, (list, tuple)):
                    raise RuntimeError("* needs a list or tuple")
                args.extend(value)
            else:
                args.append(self.eval_expression(arg))
        kwargs: dict = {}
        for keyword in node.keywords:
            value = self.eval_expression(keyword.value)
            if keyword.arg is not None:
                if keyword.arg in kwargs:
                    raise RuntimeError(f"got multiple values for keyword argument '{keyword.arg}'")
                kwargs[keyword.arg] = value
                continue
            if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
                raise RuntimeError("** needs a dict with string keys")
            twice = sorted(kwargs.keys() & value.keys())
            if twice:
                raise RuntimeError(f"got multiple values for keyword argument '{twice[0]}'")
            kwargs.update(value)
        return args, kwargs

    def _signature(self, spec: ast.arguments) -> inspect.Signature:
        """The signature of a def, its defaults evaluated now."""
        P = inspect.Parameter
        positional = spec.posonlyargs + spec.args
        defaults = [self.eval_expression(d) for d in spec.defaults]
        first_default = len(positional) - len(defaults)
        params = []
        for i, arg in enumerate(positional):
            kind = P.POSITIONAL_ONLY if i < len(spec.posonlyargs) else P.POSITIONAL_OR_KEYWORD
            default = defaults[i - first_default] if i >= first_default else P.empty
            params.append(P(arg.arg, kind, default=default))
        if spec.vararg:
            params.append(P(spec.vararg.arg, P.VAR_POSITIONAL))
        for arg, default in zip(spec.kwonlyargs, spec.kw_defaults):
            params.append(P(arg.arg, P.KEYWORD_ONLY,
                            default=P.empty if default is None else self.eval_expression(default)))
        if spec.kwarg:
            params.append(P(spec.kwarg.arg, P.VAR_KEYWORD))
        return inspect.Signature(params)

    def call_user_function(self, func_name, args, kwargs=None):
        """Call a user-defined function safely.

        The function runs on a copy of the variables, which is dropped afterwards -- its assignments are local --
        except for the names it declares `global`: those are written back.
        """
        if func_name not in self.user_functions:
            raise RuntimeError(f"Function '{func_name}' is not defined")

        func_def = self.user_functions[func_name]
        try:
            bound = func_def['signature'].bind(*args, **(kwargs or {}))
        except TypeError as e:
            raise RuntimeError(f"{func_name}(): {e}") from None
        bound.apply_defaults()

        globals_here = func_def['globals']
        self._enter_call(f"{func_name}()")
        try:
            saved_vars = self._enter_frame(globals_here)
            try:
                self.variables.update(bound.arguments)
                self._read_globals(globals_here)
                for stmt in func_def['node'].body:
                    try:
                        self.execute_ast_node(stmt)
                    except FunctionReturn as ret:
                        return ret.value
                return None
            finally:
                self._leave_frame(globals_here, saved_vars)
        finally:
            self._leave_call()

    # A user function or lambda runs on a copy of the variables, dropped when it returns: its assignments are local.
    # The names it declares `global` are the module's -- the variables restored after the outermost call. A write
    # reaches the module when the frame is left, and before it calls another (which may read it); a frame reads its
    # globals from the module on entry and again when a call returns.

    def _enter_frame(self, globals_here):
        saved_vars = self.variables.copy()
        stack = self._global_stack  # the global names of each frame running, the innermost last
        if not stack:  # called from the module: what is restored afterwards IS the module's scope
            self._module_scope = saved_vars
        else:
            self._write_globals(stack[-1])
        stack.append(globals_here)
        return saved_vars

    def _leave_frame(self, globals_here, saved_vars):
        stack = self._global_stack
        stack.pop()
        self._write_globals(globals_here)  # to the module -- not into the caller's own variables
        self.variables = saved_vars
        if stack:
            self._read_globals(stack[-1])

    def _write_globals(self, names):
        for name in names:
            if name in self.variables:
                self._module_scope[name] = self.variables[name]
                self._global_seq += 1
                self._global_written[name] = self._global_seq

    def _read_globals(self, names):
        for name in names:
            if name in self._module_scope:
                self.variables[name] = self._module_scope[name]
            else:  # not a local of the caller that happens to share the name: the module has none
                self.variables.pop(name, None)

    def _restore_loop_vars(self, names, saved_vars, mark):
        """After a comprehension: its loop variables as they were -- unless a function wrote one as a global since."""
        for name in names:
            if self._global_written.get(name, 0) > mark:
                continue
            if name in saved_vars:
                self.variables[name] = saved_vars[name]
            elif name in self.variables:
                del self.variables[name]

    _EXPRESSIONS = {
        ast.Constant: _eval_constant,
        ast.Name: _eval_name,
        ast.List: _eval_list,
        ast.Tuple: _eval_tuple,
        ast.Dict: _eval_dict,
        ast.BinOp: _eval_bin_op,
        ast.UnaryOp: _eval_unary_op,
        ast.BoolOp: _eval_bool_op,
        ast.Compare: _eval_compare,
        ast.Call: _eval_call,
        ast.IfExp: _eval_if_exp,
        ast.Subscript: _eval_subscript,
        ast.JoinedStr: _eval_joined_str,
        ast.ListComp: _eval_list_comp,
        ast.DictComp: _eval_dict_comp,
        ast.Set: _eval_set,
        ast.SetComp: _eval_set_comp,
        ast.GeneratorExp: _eval_generator_exp,
        ast.Lambda: _eval_lambda,
        ast.Attribute: _eval_attribute,
    }
