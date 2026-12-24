"""The responsibilities of the Agent class, one mixin per module; Agent (servers/agent/server.py)
inherits them all and keeps its constructor, the config reload and the ToolServer interface.

Mixins, not components (components/): every method here is part of the class's contract -- subclasses
override them, plugins call private ones, tests patch them on the class or the instance -- and works
on the instance state Agent.__init__ sets up. A component owns its state behind an API of its own.

A mixin never imports server.py at run time (server.py imports the mixins): ``self`` is annotated as
Agent for the type checker only. Each mixin's docstring names the attributes of Agent.__init__ it
relies on.
"""