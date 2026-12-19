"""Alternative execution approach using Python's ast module with safety restrictions.
This allows for loops and if statements while maintaining security.

SafeExecutor is composed of layers, each built on the one before:

    limits         size estimates, the memory reading, limit exceptions, parse_script
    executor_base  state and guards (caps, the AST check, output, clock, memory fuse)
    builtin_calls  the whitelisted builtins
    expressions    one method per expression node, assignment targets, calls of the script's functions
    statements     one method per statement node, and execute()
"""

from .statements import Statements


class SafeExecutor(Statements):
    """Safe Python executor that allows more AST features while maintaining security."""
