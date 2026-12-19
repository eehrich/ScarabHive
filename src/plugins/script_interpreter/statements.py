"""Statements: one method per node type, and the run itself (execute)."""

import ast
import sys
import time

from .errors import UnsupportedFeatureError
from .expressions import Expressions
from .limits import (
    _BINOPS,
    _INPLACE_ON_CONTAINERS,
    FunctionReturn,
    LoopBreak,
    LoopContinue,
    MemoryLimitExceeded,
    OutputLimitExceeded,
    ensure_frame_headroom,
    estimate_text_size,
    parse_script,
)


class Statements(Expressions):
    """Statements: one method per node type, and the run itself (execute)."""

    def execute_ast_node(self, node):
        """Execute an AST node safely."""
        self.check_timeout()
        handler = self._STATEMENTS.get(type(node))
        if handler is None:
            # Answered as an unsupported_feature error
            raise UnsupportedFeatureError(f"Unsupported AST node type: {type(node).__name__}")
        return handler(self, node)

    def _exec_assign(self, node):
        if not self.config.enable_variables:
            raise RuntimeError("Variable assignment is disabled")

        # Variable assignment - handle both simple and complex assignment patterns
        value = self.eval_expression(node.value)

        for target in node.targets:
            self.assign_target(target, value)

        return value

    def _exec_aug_assign(self, node):
        target_name = None
        if isinstance(node.target, ast.Name):
            target_name = node.target.id
            current_value = self.variables.get(target_name, 0)
        elif isinstance(node.target, ast.Subscript):
            # Handle subscript augmented assignment like list[0] += 1
            obj = self.eval_expression(node.target.value)
            key = self.eval_expression(node.target.slice)
            if isinstance(obj, dict):
                current_value = obj.get(key, 0)
            elif isinstance(obj, list) and isinstance(key, int):
                current_value = obj[key]
            else:
                raise RuntimeError("Unsupported subscript augmented assignment")
        else:
            raise RuntimeError(f"Unsupported augmented assignment target: {ast.dump(node.target)}")

        # Get the right-hand side value
        rhs_value = self.eval_expression(node.value)

        # Perform the operation
        binop = _BINOPS.get(type(node.op))
        if binop is None:
            raise RuntimeError(f"Unsupported augmented assignment operator: {type(node.op).__name__}")
        if isinstance(current_value, (set, dict)) and type(node.op) in _INPLACE_ON_CONTAINERS:
            binop = _INPLACE_ON_CONTAINERS[type(node.op)]
        self._guard_binop_size(node.op, current_value, rhs_value)
        new_value = binop(current_value, rhs_value)

        # Assign the new value back
        if isinstance(node.target, ast.Name):
            self.variables[target_name] = new_value
        elif isinstance(node.target, ast.Subscript):
            obj = self.eval_expression(node.target.value)
            key = self.eval_expression(node.target.slice)
            if isinstance(obj, dict):
                obj[key] = new_value
            elif isinstance(obj, list) and isinstance(key, int):
                obj[key] = new_value

        return new_value

    def _exec_expr(self, node):
        return self.eval_expression(node.value)

    def _exec_if(self, node):
        condition = self.eval_expression(node.test)
        if condition:
            result = None
            for stmt in node.body:
                result = self.execute_ast_node(stmt)
            return result
        elif node.orelse:
            result = None
            for stmt in node.orelse:
                result = self.execute_ast_node(stmt)
            return result
        return None

    def _exec_for(self, node):
        loop_start_time = time.time()

        iterable = self.eval_expression(node.iter)
        result = None
        iteration_count = 0

        for item in iterable:
            # Check timeouts
            self.check_timeout()
            self.check_loop_timeout(loop_start_time)

            iteration_count += 1
            if iteration_count > self.config.max_loop_iterations:
                raise RuntimeError(f"Loop exceeded maximum iterations: {self.config.max_loop_iterations}")

            # Set loop variable(s) - supports tuple unpacking
            self.assign_target(node.target, item)

            # Execute loop body
            try:
                for stmt in node.body:
                    result = self.execute_ast_node(stmt)
            except LoopContinue:
                continue
            except LoopBreak:
                break
        else:
            for stmt in node.orelse:
                result = self.execute_ast_node(stmt)

        return result

    def _exec_while(self, node):
        if (isinstance(node.test, ast.Constant) and node.test.value is True
                and not any(isinstance(n, (ast.Break, ast.Return, ast.Raise)) for n in ast.walk(node))):
            raise RuntimeError("Infinite 'while True' loops are not allowed: end it with break")

        loop_start_time = time.time()
        result = None
        iteration_count = 0

        while self.eval_expression(node.test):
            # Check timeouts
            self.check_timeout()
            self.check_loop_timeout(loop_start_time)

            iteration_count += 1
            if iteration_count > self.config.max_loop_iterations:
                raise RuntimeError(f"Loop exceeded maximum iterations: {self.config.max_loop_iterations}")

            # Execute loop body
            try:
                for stmt in node.body:
                    result = self.execute_ast_node(stmt)
            except LoopContinue:
                continue
            except LoopBreak:
                break
        else:
            for stmt in node.orelse:
                result = self.execute_ast_node(stmt)

        return result

    def _exec_function_def(self, node):
        func_name = node.name
        if func_name.startswith('_') or func_name in ['__builtins__', '__import__', 'eval', 'exec']:
            raise RuntimeError(f"Function name '{func_name}' is not allowed")

        # Defaults are evaluated here, once, as Python does. The signature binds a call by Python's own rules:
        # keywords, *args, **kwargs, keyword-only -- keywords were dropped silently before, f(1, b=5) ran as f(1).
        signature = self._signature(node.args)
        global_names = self._global_names(node.body)
        # a parameter or a global binds a name as an assignment does, under the same rule
        for name in [*signature.parameters, *global_names]:
            self._check_variable_name(name)
        both = sorted(set(signature.parameters) & global_names)
        if both:
            raise RuntimeError(f"name '{both[0]}' is parameter and global")
        self.user_functions[func_name] = {
            'node': node,
            'signature': signature,
            # names a `global` in the body writes through to (not those of a nested def or lambda)
            'globals': global_names,
        }
        return None

    def _exec_global(self, node):
        return None

    def _exec_return(self, node):
        if node.value is not None:
            value = self.eval_expression(node.value)
            raise FunctionReturn(value)
        else:
            raise FunctionReturn(None)

    def _exec_break(self, node):
        raise LoopBreak()

    def _exec_continue(self, node):
        raise LoopContinue()

    def _exec_pass(self, node):
        return None

    def _exec_import(self, node):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
            raise UnsupportedFeatureError(f"Import statements are not allowed in sandbox: import {', '.join(modules)}")
        else:  # ast.ImportFrom
            module = node.module or ''
            names = [alias.name for alias in node.names]
            raise UnsupportedFeatureError(f"Import statements are not allowed in sandbox: from {module} import {', '.join(names)}")

    def _exec_try(self, node):
        result = None
        exception_caught = False
        outer_error = sys.exc_info()[1]

        try:
            # Execute try block
            for stmt in node.body:
                result = self.execute_ast_node(stmt)

        except FunctionReturn:
            # Don't catch function returns - let them pass through
            raise
        except Exception as e:
            # Handle exceptions - check except handlers
            exception_caught = True

            for handler in node.handlers:
                # Check if this handler matches the exception
                if handler.type is None:  # bare except:
                    should_handle = True
                else:
                    # For simplicity, we'll handle common built-in exception types by name
                    handler_type_name = None
                    if isinstance(handler.type, ast.Name):
                        handler_type_name = handler.type.id

                    # Map common exceptions
                    exception_name = type(e).__name__
                    should_handle = (
                        handler_type_name == exception_name or
                        handler_type_name == 'Exception' or  # Catch all
                        (handler_type_name == 'ValueError' and isinstance(e, (ValueError, RuntimeError))) or
                        (handler_type_name == 'TypeError' and isinstance(e, TypeError)) or
                        (handler_type_name == 'ZeroDivisionError' and isinstance(e, ZeroDivisionError))
                    )

                if should_handle:
                    # Bind exception to variable if specified
                    if handler.name:
                        self.variables[handler.name] = self._exception_text(e)

                    # Execute except block
                    try:
                        for stmt in handler.body:
                            result = self.execute_ast_node(stmt)
                    except FunctionReturn:
                        # Don't catch function returns - let them pass through
                        raise

                    exception_caught = False  # Exception was handled
                    break

            # If no handler caught the exception, re-raise it
            if exception_caught:
                raise

        else:
            # Execute else block if no exception occurred
            if node.orelse:
                try:
                    for stmt in node.orelse:
                        result = self.execute_ast_node(stmt)
                except FunctionReturn:
                    # Don't catch function returns - let them pass through
                    raise

        finally:
            # A break, continue, return or raise in the finally block replaces the error on its way out, as in
            # Python -- but not an output or memory limit, which ends the script whatever it does.
            error = sys.exc_info()[1]
            try:
                for stmt in node.finalbody:
                    self.execute_ast_node(stmt)
            finally:
                if error is not outer_error and isinstance(error, (OutputLimitExceeded, MemoryLimitExceeded)):
                    raise error

        return result

    def _exec_raise(self, node):
        if node.exc is None:
            # Re-raise current exception
            raise
        else:
            # Evaluate exception expression
            exc_value = self.eval_expression(node.exc)
            if isinstance(exc_value, str):
                # Convert string to RuntimeError
                raise RuntimeError(exc_value)
            elif callable(exc_value):
                # Call exception constructor
                if node.cause is not None:
                    raise exc_value() from self.eval_expression(node.cause)
                else:
                    raise exc_value()
            else:
                raise exc_value

    @staticmethod
    def _global_names(body) -> set:
        names: set = set()
        todo = list(body)
        while todo:
            node = todo.pop()
            if isinstance(node, ast.Global):
                names.update(node.names)
            elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                todo.extend(ast.iter_child_nodes(node))
        return names

    def execute(self, code):
        """Execute Python code with loop and if statement support."""
        self.start_time = time.time()
        self.output_buffer.clear()
        self._output_len = 0
        self._rss_start = None
        self._next_memory_check = 0.0
        self._call_depth = 0
        ensure_frame_headroom()
        
        try:
            # Parse the code
            tree = parse_script(code)
            
            # Execute each statement
            last_result = None
            for i, node in enumerate(tree.body):
                result = self.execute_ast_node(node)
                # If this is the last statement and it's an expression, capture its result
                if i == len(tree.body) - 1 and isinstance(node, ast.Expr) and result is not None:
                    last_result = result
            
            # If we have a single expression that produced a result, print it
            if (len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr) and 
                last_result is not None and not self.output_buffer):
                self.safe_print(last_result)
            
            return {
                "success": True,
                "output": "\n".join(self.output_buffer),
                "variables": dict(self.variables),
                "execution_time": time.time() - self.start_time,
                "error": None
            }
            
        except (Exception, OutputLimitExceeded, MemoryLimitExceeded) as e:
            from .errors import SyntaxError as ScriptSyntaxError
            from .errors import format_error_for_llm

            # str() of an error whose argument is a huge container (a KeyError
            # on a tuple key, ValueError(big_list)) is the same long C call as
            # str() of the container.
            if estimate_text_size(e.args, self._max_seq_len) > self._max_seq_len:
                e = ValueError(self._exception_text(e)).with_traceback(e.__traceback__)
            
            # By type only: matching words in the message ("expected",
            # "incomplete") made `raise ValueError("expected a number")` and
            # an unpacking error syntax errors without a line.
            if isinstance(e, (SyntaxError, ScriptSyntaxError)):
                error_info = format_error_for_llm(ScriptSyntaxError(str(e)), code)
            else:
                error_info = format_error_for_llm(e, code)
                
            return {
                "success": False,
                "output": "\n".join(self.output_buffer),
                "variables": dict(self.variables),
                "execution_time": time.time() - self.start_time if self.start_time else 0,
                "error": error_info
            }

    _STATEMENTS = {
        ast.Assign: _exec_assign,
        ast.AugAssign: _exec_aug_assign,
        ast.Expr: _exec_expr,
        ast.If: _exec_if,
        ast.For: _exec_for,
        ast.While: _exec_while,
        ast.FunctionDef: _exec_function_def,
        ast.Global: _exec_global,
        ast.Return: _exec_return,
        ast.Break: _exec_break,
        ast.Continue: _exec_continue,
        ast.Pass: _exec_pass,
        ast.Import: _exec_import,
        ast.ImportFrom: _exec_import,
        ast.Try: _exec_try,
        ast.Raise: _exec_raise,
    }
