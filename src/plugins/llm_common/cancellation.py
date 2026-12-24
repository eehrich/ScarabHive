"""``await_call``, the name some clients know the core's function by."""
from agent_system.llm.retry_utils import execute_with_cancellation as await_call

__all__ = ["await_call"]
