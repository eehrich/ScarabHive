"""Phase 2 of a run: the step loop (_execute_llm_loop) and the LLM call of one step.

run.py drives it between Phase 1 and Phase 3 (run_phases.py). One module per part of a step, each a
mixin that LLMLoopMixin gathers:

- loop.py: _execute_llm_loop -- the run's setup and the steps -- and _run_step, the order of a
  step's phases
- state.py: LoopState (what lives across the steps), StepState (one step), StepEnd
- step.py: the phases around the call -- open the step, the pre- and post-LLM hooks, the answer
  recorded and shown, an empty answer, the end of the step; the events a cancel ends the run with
- step_llm.py: which LLM answers the step, and the fallback a failed call moves to
- fallback.py: the call with its retries -- what each error means, which LLM is blocked
- llm_call.py: the LLM call itself, streaming or polled
- answer.py: an answer without tool calls -- continue, or the final answer
- tool_step.py: an answer with tool calls -- loop detection, the tools, the history after them

What belongs to the request lives on the state objects, never on the agent, which serves concurrent
requests.
"""
from .loop import LLMLoopMixin

__all__ = ["LLMLoopMixin"]
