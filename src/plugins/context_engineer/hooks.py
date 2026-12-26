"""Context Engineer Plugin - Hook implementations.

``ContextEngineerPlugin`` applies layered compaction strategies to optimize
context usage. This module holds the class with its configuration; the hook
itself and its helpers live in the ``hooks_*`` modules the class is composed
of (the engineer_context hook in hooks_engineer.py). Names callers and tests
read from here are re-exported.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any

from agent_system.hooks import SchemaBasedPluginHook
from agent_system.paths import data_path
from agent_system.utils.params import as_bool

from .compaction import (
    CompactionConfig,
    _coerce,
    unknown_config_keys,
)
from .compaction_config import PLUGIN_LEVEL_KEYS
from .hooks_context_tools import ContextTools, _one_line, _ref_kind  # noqa: F401 - re-exported
from .hooks_engineer import (  # noqa: F401 - re-exported
    HISTORY_LIMIT,
    EngineerContextPipeline,
    _person_turn_behind_injections,
)
from .hooks_hysteresis import _HysteresisMark
from .hooks_restoration import _RESTORATION_HEADER, _RESTORATION_MARKER, _ShownBlock  # noqa: F401 - re-exported
from .hooks_session_sweep import (  # noqa: F401 - re-exported, the same objects
    _SWEEP_LAST_RUN,
    _SWEEP_LOCK,
    _SWEEP_RUNNING,
    _SWEEPING_SUFFIX,
    SessionDataSweep,
)
from .hooks_sessions import SessionComponents
from .hooks_shared_vectors import (  # noqa: F401 - re-exported, the same objects
    _SHARED_STORE_FAILED_AT,
    _SHARED_STORE_RETRY_SECONDS,
    _SHARED_VECTOR_STORES,
    _SHARED_VECTOR_STORES_LOCK,
    _SHARED_VECTORS_DIRNAME,
    _shared_vector_store,
)
from .hooks_summary_clients import SummaryClients
from .hooks_tokens import TokenReading, _context_window  # noqa: F401 - re-exported

logger = logging.getLogger(__name__)


class ContextEngineerPlugin(
    EngineerContextPipeline,
    SessionComponents,
    SessionDataSweep,
    SummaryClients,
    TokenReading,
    ContextTools,
    SchemaBasedPluginHook,
):
    """Schema-based plugin for advanced context engineering.
    
    Implements layered compaction strategy:
    1. Reversible: Store tool results and attached files, evict media
    2. Semi-Reversible: Archive old messages with summaries
    3. Irreversible: Drop very old messages
    
    All stored information can be retrieved via tools.
    
    Configuration is loaded from schema.yaml.
    """
    
    def __init__(
        self,
        plugin_dir: Path | str,
        stats_history: list[dict[str, Any]] | None = None,
        history_callback: Any = None,
        server_config: Any = None,
        name: str | None = None,
    ):
        """Initialize the context engineer plugin.
        
        Args:
            plugin_dir: Directory containing schema.yaml
            stats_history: Optional list for web UI tracking
            history_callback: Optional callback to invoke after adding history events
            server_config: tool server configuration
            name: Plugin instance name
        """
        super().__init__(plugin_dir, server_config, name)

        self.stats_history = stats_history
        self.history_callback = history_callback
        
        # Session tracking (with TTL to prevent memory leak)
        # Per session: the reference point of the hysteresis (_HysteresisMark).
        self._hysteresis_marks: OrderedDict[str, _HysteresisMark] = OrderedDict()
        # Per session: the restoration block its prompt carries (_ShownBlock).
        self._shown_blocks: OrderedDict[str, _ShownBlock] = OrderedDict()
        self._session_components: dict[str, dict[str, Any]] = {}
        # Sessions with an in-flight compaction. Their stores (tool_store /
        # archival_memory) must NOT be closed by eviction while a compaction
        # holds references and is mid-flight on a worker thread (use-after-close).
        self._active_compactions: set[str] = set()
        # Sessions whose directory already exists while their components are
        # still being built. Neither set above knows them yet, so the TTL
        # sweep consults this one before deleting anything (reserved BEFORE
        # mkdir, released after registration).
        self._creating: set[str] = set()
        # One summary client per llm profile (tool_result_summary_profile), held
        # by what it is built from: a config reload that changes the model behind
        # the profile reaches the next summary.
        from agent_system.llm.factory import ProfileClients
        self._summary_llms = ProfileClients(on_error=lambda profile, exc: logger.warning(
            "[ContextEngineer] no summary client for profile %r, none will be written: %s", profile, exc))

        self.apply_config(None)

        logger.info(
            f"ContextEngineerPlugin initialized: "
            f"thresholds=L1:{self.layer1_threshold}/L2:{self.layer2_threshold}/"
            f"L3:{self.layer3_threshold}, target={self.target_tokens}, "
            f"min_tokens_between={self.min_tokens_between_compactions}, "
            f"deduplicate_media={self.deduplicate_media}, "
            f"compact_media_after_user_message={self.compact_media_after_user_message}, "
            f"compact_media_after_final_response={self.compact_media_after_final_response}, "
            f"always_compact_media_keep_last={self.always_compact_media_keep_last}, "
            f"max_messages={self.max_messages}"
        )

    def apply_config(self, values: dict[str, Any] | None) -> None:
        """Take the plugin's configuration as ONE mapping.

        ``values`` comes from config/plugins.yaml and wins over the defaults in
        schema.yaml. Every CompactionConfig field is set as an attribute of the
        same name, because the compaction thresholds are also read directly
        here (engineer_context checks them before deciding to run at all).

        This replaces three hand-maintained lists that all had to name the same
        key — read it in server.py, copy it onto this object, name it a third
        time when constructing CompactionConfig. A key missing from any of them
        was dropped in silence. Measured on the shipped config: 5 of 25
        settings never arrived. A loop over the dataclass fields cannot forget
        one, and unknown_config_keys() covers the other half — a key whose NAME
        is wrong maps to nothing and now says so.
        """
        merged = {**(self.get_config() or {}), **(values or {})}

        unknown = unknown_config_keys(merged)
        if unknown:
            logger.warning(
                "[ContextEngineer] these config keys reach nothing and are "
                "ignored: %s — check the spelling against CompactionConfig's "
                "fields or PLUGIN_LEVEL_KEYS",
                ", ".join(unknown),
            )

        self._config = merged

        # Compaction settings: one attribute per dataclass field, defaults from
        # the dataclass itself so there is no second copy of them anywhere.
        for f in fields(CompactionConfig):
            # A field with a default_factory has no `default` -- it holds
            # MISSING, which is truthy and not iterable. Running the factory
            # is what the dataclass constructor does; this loop sets the
            # attributes itself and has to do the same. (Before, the one list
            # field was saved from MISSING only by schema.yaml happening to
            # carry `default: []`.)
            fallback = f.default_factory() if f.default_factory is not MISSING else f.default
            setattr(self, f.name, _coerce(merged[f.name], f.type, f.name, fallback)
                    if f.name in merged else fallback)

        # Plugin-level settings — the ones with no CompactionConfig field.
        # PLUGIN_LEVEL_KEYS must list exactly these, or unknown_config_keys()
        # would report a key that is in fact used.
        self._session_ttl_seconds = int(merged.get("session_ttl_seconds", 7200))
        self._max_tracked_sessions = int(merged.get("max_tracked_sessions", 100))
        # Off unless the operator's config turns it on. A background job that
        # deletes directories must never start because someone merely
        # instantiated the plugin — a test suite did exactly that against the
        # real data/context_engineer and swept 18,000 local session
        # directories before this default was 0.
        self._session_data_ttl_days = int(merged.get("session_data_ttl_days", 0))
        self.enable_semantic_search = as_bool(merged.get("enable_semantic_search", False))
        self.core_memory_max_tokens = int(merged.get("core_memory_max_tokens", 2000))
        self._storage_base = Path(merged.get("storage_path") or data_path("context_engineer"))
        # Named sets of values an agent's override picks with `profile:`
        # (_compaction_config). A profile's keys are checked like the plugin's:
        # a misspelled one would keep nothing it was meant to keep.
        profiles = merged.get("profiles") or {}
        if not isinstance(profiles, dict):
            logger.warning("[ContextEngineer] config 'profiles' is not a mapping and is ignored: %r", profiles)
            profiles = {}
        self._profiles: dict[str, dict[str, Any]] = {}
        for name, values in profiles.items():
            if not isinstance(values, dict):
                logger.warning("[ContextEngineer] profile %r is not a mapping and is ignored", name)
                continue
            bad = sorted(set(unknown_config_keys(values)) | (set(values) & PLUGIN_LEVEL_KEYS))
            if bad:
                logger.warning("[ContextEngineer] profile %r: keys that reach no setting are ignored: %s",
                               name, ", ".join(bad))
            self._profiles[str(name)] = {k: v for k, v in values.items() if k not in bad}
