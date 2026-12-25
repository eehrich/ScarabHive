"""agent-cli's commands, one module per command family; agent_cli dispatches and imports a module when it is asked for.

run.py (with one_shot.py) is `run` and `chat`; runs.py, plugins.py, mcp.py, hooks.py, reload.py and sandbox.py need no
agent; table.py is the table they print. `users` is cli_utils/users.py.
"""
