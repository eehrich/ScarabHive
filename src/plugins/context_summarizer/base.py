"""What every context_summarizer part shares: configuration, the history of runs, the summarizer LLM."""

from __future__ import annotations

import itertools
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent_system.hooks import HookContext, SchemaBasedPluginHook
from agent_system.utils.params import as_bool

logger = logging.getLogger(__name__)


class SummarizerBase(SchemaBasedPluginHook):
    """What every context_summarizer part shares: configuration, the history of runs, the summarizer LLM."""

    MAX_HISTORY = 1000

    def __init__(self, plugin_dir: Path | str, summarization_history: List[Dict[str, Any]] | None = None,
                 server_config: Any = None, name: str | None = None):
        """Initialize the context summarizer plugin.

        Args:
            plugin_dir: Directory containing schema.yaml
            summarization_history: Optional list to track summarization events for web UI
            server_config: tool server configuration
            name: Plugin instance name
        """
        super().__init__(plugin_dir, server_config, name)

        # Web UI history tracking
        self.summarization_history = summarization_history

        # injected_by of the summary messages: written by this plugin instance, not by a person
        self.summary_mark = self.name

        # Session tracking for rate limiting (with LRU eviction)
        self._last_summarization_time: Dict[str, float] = {}  # session_id -> timestamp

        self._event_ids = itertools.count(1)

        self.apply_config(None)

        # Store system_config for later LLM instantiation
        self._system_config = None
        # Set by a test: that client answers. Otherwise the client of llm_profile as the agent's config
        # resolves it now -- a config reload that changes its model reaches the next summary.
        self._summarizer_llm = None
        from agent_system.llm.factory import ProfileClients
        self._summarizer_llms = ProfileClients(on_build=self._summarizer_built, on_error=self._summarizer_failed)

        logger.info(
            f"ContextSummarizerPlugin initialized: trigger={self.trigger_percentage:.0%} of context window, "
            f"max_messages={self.max_messages or 'disabled'}, "
            f"chunk_size={self.chunk_size}, max_chunks={self.max_chunks}, preserve_recent={self.preserve_recent}, "
            f"llm_profile={self.llm_profile}, min_time_between={self.min_time_between}s"
        )

    def apply_config(self, values: Optional[Dict[str, Any]] = None) -> None:
        """Take the plugin's configuration as ONE mapping.

        ``values`` comes from config/plugins.yaml and wins over the defaults
        schema.yaml declares. One place reads a key, so there is no second copy
        that can drift.

        What this replaced: server.py kept its OWN default table and then
        copied every value onto this object. Two of its fallbacks were wrong
        and nothing said so.

        - ``llm_profile`` fell back to 'fast', a profile config/llm.yaml does
          not define at all.
        - ``summary_prompt_template`` fell back to '' — and since the prompt is
          built as ``template.replace('{messages}', …)``, an empty template
          yields an EMPTY prompt: the messages are never substituted in,
          because the replace runs on the template. Measured on the production
          path (server + the shipped plugins.yaml): len 0. The summarizer was
          calling the LLM with an empty user message and putting whatever came
          back in place of real conversation.

        Both went unnoticed because plugins.yaml sets neither key, so the
        fallback was always the effective value, and because the copy happened
        AFTER the schema had resolved the correct default — overwriting it.
        """
        config = {**(self.get_config() or {}), **(values or {})}

        self._max_tracked_sessions = int(config.get('max_tracked_sessions', 200))
        self.trigger_percentage = float(config.get('summarization_trigger_percentage', 0.60))
        self.chunk_size = int(config.get('summarization_chunk_size', 10))
        self.max_chunks = int(config.get('max_chunks', 10))  # Limit parallel LLM calls
        self.preserve_recent = int(config.get('preserve_recent_count', 10))
        self.preserve_system = as_bool(config.get('preserve_system_messages', True))
        self.llm_profile = str(config.get('llm_profile', 'turbo'))
        self.prompt_template = str(config.get('summary_prompt_template', ''))
        self.min_reduction = float(config.get('min_summary_reduction', 0.3))
        self.max_preview_length = int(config.get('max_message_preview_length', 5000))
        self.min_time_between = float(config.get('min_time_between_summarizations', 200.0))
        self.max_messages = int(config.get('max_messages', 0))  # 0 = disabled

        if not self.prompt_template.strip():
            # Never summarise with an empty instruction. Refusing loudly beats
            # sending an empty prompt and storing the answer as a summary.
            raise ValueError(
                "context_summarizer: summary_prompt_template is empty — the "
                "summarisation prompt would be empty and the result would "
                "replace real conversation. Check schema.yaml's default."
            )

    def _record(self, event: Dict[str, Any]) -> None:
        """Add an event to the panel's history, newest last, bounded: skipped runs repeat on every call above the
        threshold."""
        event['id'] = next(self._event_ids)
        event['timestamp'] = datetime.now(timezone.utc).isoformat()
        self.summarization_history.append(event)
        del self.summarization_history[:-self.MAX_HISTORY]

    def _get_summarizer_llm(self, context: HookContext):
        """Get or create LLM instance with configured llm_profile.
        
        Args:
            context: Hook context with agent and system_config
            
        Returns:
            LLM instance configured with self.llm_profile
        """
        if self._summarizer_llm is not None:
            return self._summarizer_llm

        # Get system_config from context
        if not context.agent or not hasattr(context.agent, 'system_config'):
            logger.warning("[ContextSummarizer] No system_config available, falling back to context.llm")
            return context.llm

        # create_llm_from_profile (ProfileClients' build) forwards EVERY resolved field. Listing the
        # factory arguments by hand (pre-registry make_llm) dropped thinking_level, max_tokens,
        # safety_settings, service_tier and provider_routing - harmless for
        # the profile configured today, silently wrong the moment this points
        # at an OpenRouter profile. It also gets batch wrapping right, which
        # the hand-rolled call never did.
        llm = self._summarizer_llms.get(context.agent.system_config, self.llm_profile)
        if llm is None:
            logger.warning("[ContextSummarizer] Falling back to context.llm")
            return context.llm
        return llm

    def _summarizer_built(self, llm) -> None:
        logger.info(
            f"[ContextSummarizer] Created LLM instance with profile '{self.llm_profile}' "
            f"(model: {getattr(llm, 'model_name', 'unknown')})"
        )

    def _summarizer_failed(self, profile: str, error: Exception) -> None:
        logger.error(f"[ContextSummarizer] Failed to create LLM with profile '{profile}': {error}")
