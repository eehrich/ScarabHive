"""Per-session components of the context engineer: stores, strategy, eviction.

Split out of hooks.py as the ``SessionComponents`` mixin of ``ContextEngineerPlugin``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import fields
from typing import TYPE_CHECKING, Any

from .archival_memory import ArchivalMemory
from .compaction import (
    PLUGIN_LEVEL_KEYS,
    WINDOW_SHARES,
    CompactionConfig,
    LayeredCompactionStrategy,
    compaction_config_from,
    unknown_config_keys,
)
from .compaction_config import PROFILE_KEY
from .core_memory import CoreMemory
from .hooks_shared_vectors import _shared_vector_store
from .media_store import MediaStore
from .tool_result_store import ToolResultStore

if TYPE_CHECKING:
    from .hooks import ContextEngineerPlugin

logger = logging.getLogger(__name__)


class SessionComponents:
    """Mixin of ContextEngineerPlugin: builds, configures and evicts a session's components."""

    def _cleanup_expired_sessions(self: ContextEngineerPlugin) -> None:
        """Remove expired session components based on TTL and max count."""
        current_time = time.time()
        
        # First: TTL-based cleanup. Never evict a session with an in-flight
        # compaction - closing its stores mid-operation is a use-after-close.
        expired = [
            sid for sid, components in self._session_components.items()
            if sid not in self._active_compactions
            and (current_time - components.get("last_accessed", 0)) > self._session_ttl_seconds
        ]
        for sid in expired:
            self.cleanup_session(sid)

        # Second: LRU eviction if still over limit (also skips active sessions)
        if len(self._session_components) > self._max_tracked_sessions:
            # Sort by last_accessed, evict oldest non-active sessions
            sorted_sessions = sorted(
                (kv for kv in self._session_components.items() if kv[0] not in self._active_compactions),
                key=lambda x: x[1].get("last_accessed", 0)
            )
            evict_count = len(self._session_components) - self._max_tracked_sessions
            for sid, _ in sorted_sessions[:evict_count]:
                self.cleanup_session(sid)

    def _compaction_config(self: ContextEngineerPlugin, overrides: dict[str, Any]) -> CompactionConfig:
        """Plugin values with an agent's overrides on top, by field name."""
        # Mapping by name drops a misspelled key without a word; plugins.yaml is
        # checked in apply_config, an agent's hooks.overrides only here.
        # `profile` is an agent's key alone: in plugins.yaml it would pick nothing.
        unknown = unknown_config_keys({k: v for k, v in overrides.items() if k != PROFILE_KEY})
        if unknown:
            logger.warning(
                "[ContextEngineer] agent override keys that reach no setting "
                "(misspelled?): %s", ", ".join(unknown))
        plugin_level = sorted(set(overrides) & PLUGIN_LEVEL_KEYS)
        if plugin_level:
            logger.warning(
                "[ContextEngineer] agent override keys that only plugins.yaml can "
                "set, ignored per agent: %s", ", ".join(plugin_level))
        # A key left blank (None) sets nothing and keeps the plugin's value.
        # Read as a value, a blank tool_result_summary_tools became the empty
        # list -- every tool -- over the plugin's own patterns.
        set_here = {k: v for k, v in overrides.items()
                    if k not in PLUGIN_LEVEL_KEYS and k != PROFILE_KEY and v is not None}
        # A named profile (plugins.yaml, profiles) lies between the plugin's
        # values and the agent's own: one line keeps a family of agents on a
        # set of values the plugin-wide ones have moved away from. A name that
        # is not there gets the plugin's values -- said loudly, since those
        # may be the ones the profile was meant to keep the agent off.
        name = overrides.get(PROFILE_KEY)
        if name is not None and not isinstance(name, str):
            logger.warning("[ContextEngineer] agent override profile %r is not a name -- the plugin's values apply", name)
            name = None
        profile = self._profiles.get(name, {}) if name else {}
        if name and name not in self._profiles:
            logger.warning(
                "[ContextEngineer] agent override names profile %r, which plugins.yaml does not "
                "define (profiles: %s) -- the plugin's values apply", name, ", ".join(self._profiles) or "none")
        # Who writes tokens means tokens: an agent's own threshold is not bound
        # to the window by a share it merely inherited -- from the plugin or a
        # profile. A launcher agent's 800k on a 1M model, or a test agent's
        # 9,000,000 for "never", would otherwise come down to a share of the window.
        unbound = {share: 0.0 for tokens, share in WINDOW_SHARES.items()
                   if tokens in set_here and share not in set_here}
        return compaction_config_from({
            **{f.name: getattr(self, f.name) for f in fields(CompactionConfig)},
            **{k: v for k, v in profile.items() if v is not None},
            **set_here,
            **unbound,
        })

    def _get_session_components(self: ContextEngineerPlugin, session_id: str,
                                overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """Get or create session-scoped components.

        Args:
            session_id: Session identifier
            overrides: Optional per-agent overrides for CompactionConfig fields.
                Sourced from ``context.hook_config`` in ``engineer_context``.
                A caller without them (a tool) keeps what is
                there; a caller with different ones replaces the compaction
                config. The stores keep the settings they were created with.

        Returns:
            Dict with tool_store, core_memory, archival_memory
        """
        if session_id in self._session_components:
            components = self._session_components[session_id]
            components["last_accessed"] = time.time()
            # Whoever creates the components first used to fix their config for
            # good. The tools (/compact, list, read) arrive without the agent's
            # hooks.overrides, so a tool call before the session's first step
            # replaced an agent's own thresholds with the plugin defaults. The
            # hook always brings them; apply them.
            if overrides and overrides != components.get("overrides"):
                components["strategy"].config = self._compaction_config(overrides)
                components["overrides"] = dict(overrides)
            return components

        ov = overrides or {}
        if session_id not in self._session_components:
            # Reserve the name BEFORE the directory exists: the TTL sweep runs
            # on its own thread and skips every name in _creating. Without the
            # reservation there is a window between mkdir and the registration
            # at the end of this block in which the directory is on disk but
            # no set knows the session — the sweep's first run after a deploy,
            # with ~1800 legacy directories, is exactly when that window bites.
            self._creating.add(session_id)
            try:
                # Create session-specific storage paths
                session_path = self._storage_base / session_id
                session_path.mkdir(parents=True, exist_ok=True)
            
                # Initialize components
                # The session_id is load-bearing, not decoration: every write that
                # omits it falls back to "default", while list/search read with the
                # REAL id and find nothing. Measured before this: a compaction
                # stored a result, and list(section='tool_results') answered
                # "0 of 0" — the agent could not see its own catalogue, and the
                # system prompt telling it to look there was a dead instruction.
                # Setting it on the store fixes every call site at once.
                tool_store = ToolResultStore(session_path / "tool_results.db",
                                             session_id=session_id)
                core_memory = CoreMemory(storage_path=session_path / "core_memory.json",
                                         max_tokens=self.core_memory_max_tokens)
                shared_store = (_shared_vector_store(self._storage_base)
                                if self.enable_semantic_search else None)
                archival_memory = ArchivalMemory(
                    session_path / "archive.db",
                    session_id=session_id,
                    enable_semantic_search=self.enable_semantic_search,
                    # Used only when there is no shared store (non-chromadb
                    # backend): the session then keeps its own, as before.
                    vector_store_path=session_path / "vectors" if self.enable_semantic_search else None,
                    vector_store=shared_store,
                )
            
                # Per-agent hook overrides relax fields like `tool_result_keep_last`
                # for media-heavy agents (an image agent, repeated comfyui image
                # loads) without touching the plugin-wide default for everyone else.
                # By field name, so an override now works for EVERY field — the
                # hand-written list this replaces silently ignored an override for
                # any field its author had not thought to include, and three of
                # them (store_media_before_compaction, media_store_ttl_seconds,
                # media_store_max_files) were not even wired to `_o`.
                compaction_config = self._compaction_config(ov)

                # Initialize media store for inline media preservation. From the
                # session's config, not the plugin's: built from the plugin
                # attributes, an agent's media_store_* overrides reached nothing.
                media_store = None
                if compaction_config.store_media_before_compaction:
                    media_store = MediaStore(
                        storage_path=session_path / "media",
                        ttl_seconds=compaction_config.media_store_ttl_seconds,
                        max_files=compaction_config.media_store_max_files
                    )
            
                logger.info(
                    f"[ContextEngineer] Created CompactionConfig for session {session_id}: "
                    f"max_messages={compaction_config.max_messages}, "
                    f"always_compact_media_keep_last={compaction_config.always_compact_media_keep_last}"
                )
            
                # Create strategy
                strategy = LayeredCompactionStrategy(
                    tool_store=tool_store,
                    core_memory=core_memory,
                    archival_memory=archival_memory,
                    config=compaction_config,
                    media_store=media_store
                )
            
                self._session_components[session_id] = {
                    "tool_store": tool_store,
                    "core_memory": core_memory,
                    "archival_memory": archival_memory,
                    "media_store": media_store,
                    "strategy": strategy,
                    "overrides": dict(ov),
                    "last_accessed": time.time()
                }
            
                # Cleanup expired sessions periodically
                self._cleanup_expired_sessions()
                self._maybe_start_sweep()
            
                logger.debug(f"Created session components for {session_id}")
            finally:
                self._creating.discard(session_id)

        return self._session_components[session_id]

    def cleanup_session(self: ContextEngineerPlugin, session_id: str) -> None:
        """Clean up session resources.
        
        Args:
            session_id: Session to clean up
        """
        if session_id in self._session_components:
            components = self._session_components[session_id]
            
            # Close database connections
            if "archival_memory" in components:
                components["archival_memory"].close()
            if "tool_store" in components:
                components["tool_store"].close()
            
            del self._session_components[session_id]
            # The hysteresis mark stays (see _MAX_HYSTERESIS_MARKS).

            logger.debug(f"Cleaned up session components for {session_id}")
