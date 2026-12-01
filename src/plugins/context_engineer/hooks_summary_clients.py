"""The LLM clients that write tool-result summaries and prune checkpoints.

Split out of hooks.py as the ``SummaryClients`` mixin of ``ContextEngineerPlugin``.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from agent_system.hooks import HookContext

from .compaction import CompactionConfig

from plugins.llm_common.agentless import book_as_agentless

if TYPE_CHECKING:
    from .hooks import ContextEngineerPlugin

logger = logging.getLogger(__name__)


def _answer_text(answer: Any) -> str | None:
    """A summary or checkpoint model's answer as text; None for an error the client handed back as its answer
    (llm_openai's chat() returns {"_llm_error": ...} as JSON text): taken as text it replaced the work state."""
    text = answer if isinstance(answer, str) else str(answer)
    try:
        failed = "_llm_error" in json.loads(text) if text.lstrip().startswith("{") else False
    except (ValueError, TypeError):
        failed = False
    if failed:
        logger.warning("context_engineer: the model call failed: %s", text[:300])
        return None
    return text


class SummaryClients:
    """Mixin of ContextEngineerPlugin: the summary and checkpoint writers handed to the strategy."""

    def _summarizer(self: ContextEngineerPlugin, context: HookContext, cfg: CompactionConfig):
        """What writes the summary of a long tool result, or None for none.

        The engine knows nothing of profiles or clients; it calls this. Every
        failure ends as None there, and the result is stored all the same.
        """
        profile = cfg.tool_result_summary_profile
        if not profile or cfg.tool_result_summary_from <= 0:
            return None
        system_config = getattr(getattr(context, "agent", None), "system_config", None)
        if system_config is None:
            return None
        # Asked here, not in the call: without a client there is no summary,
        # and a selection made on one that cannot be built would take every
        # long result out of the conversation for a pointer nobody writes.
        llm = self._summary_llm(system_config, profile)
        if llm is None:
            return None
        token = getattr(context, "cancellation_token", None)

        async def summarize(text: str, tool_name: str) -> str | None:
            from datetime import datetime as _dt
            from agent_system.llm.models import ChatMessage
            prompt = (f"Summarize what this {tool_name} result says, for another agent that must act on it "
                      f"without seeing the original. Keep every decision, number, name, path and open "
                      f"question; drop repetition and ceremony. No preamble, no markdown headings.\n\n{text}")
            # The time limit is the engine's, for the whole round: it knows how
            # many results share it. The token ends the call when the user
            # stops the turn.
            answer = await llm.chat(
                messages=[ChatMessage(role="user", content=prompt, timestamp=_dt.now())],
                cancellation_token=token)
            return _answer_text(answer)

        return summarize

    def _checkpointer(self: ContextEngineerPlugin, context: HookContext, cfg: CompactionConfig):
        """What writes the checkpoint of a prune (prompt -> text), or None for none: no profile, no client."""
        profile = cfg.prune_checkpoint_profile
        system_config = getattr(getattr(context, "agent", None), "system_config", None)
        if not profile or system_config is None:
            return None
        llm = self._summary_llm(system_config, profile)
        if llm is None:
            return None
        token = getattr(context, "cancellation_token", None)

        async def write(prompt: str) -> str | None:
            from datetime import datetime as _dt
            from agent_system.llm.models import ChatMessage
            answer = await llm.chat(
                messages=[ChatMessage(role="user", content=prompt, timestamp=_dt.now())],
                cancellation_token=token)
            return _answer_text(answer)

        return write

    def _summary_llm(self: ContextEngineerPlugin, system_config: Any, profile: str):
        """The summary client of the profile, kept until the config changes -- a
        failure too (None): a profile that does not resolve would otherwise be
        rebuilt, and logged, for every single result. No agent wires it: its calls are booked as agent-less, or
        the summaries' and checkpoints' cost reached no ledger (measured: none of them in the usage tracker)."""
        llm = self._summary_llms.get(system_config, profile)
        if llm is not None:
            book_as_agentless(llm)
        return llm
