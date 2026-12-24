"""LLM provider registry: which plugin builds the client for a provider name, imported on first use.

Providers are plugins under ``src/plugins/`` with ``type = ["llm-provider"]`` in their ``plugin.toml``. The manifest
declares the names a plugin serves for each seam (SEAMS), its ``provider.py`` exports the factories. A plugin may serve
only some seams: one without ``provides`` is not reachable through ``chat()``.

Looking up a name reads the manifests only and then imports the one plugin that declares it, so unused providers and
their SDKs are never imported and the order in which plugins load does not matter.

``build_client`` is the one place a chat client is constructed. The root conftest.py replaces it with a fake (the
original stays available as ``_orig_build_client``), so whoever uses it imports it late.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import logging
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, Optional, TYPE_CHECKING, cast

from ..plugins.plugin_manifest import read_manifest_table
from .cache_key import cache_life_minutes

if TYPE_CHECKING:
    from agent_system.config.models import LLMModelConfig
    from agent_system.llm.batch.base import BatchProviderClient
    from agent_system.llm.image import ImageClient
    from agent_system.llm.models import LLMClient
    from agent_system.llm.tts import TTSClient

logger = logging.getLogger(__name__)

#: A provider factory builds a ready client from a RESOLVED model config
#: (profile lookup, llm_params overlay, and system defaults already applied
#: by the resolver in factory.py).
ProviderFactory = Callable[..., "LLMClient"]
#: A batch backend factory returns the queue backend for one batch provider,
#: or None when it cannot come up (e.g. no API key) — the caller logs skips.
BatchBackendFactory = Callable[..., Optional["BatchProviderClient"]]

PLUGIN_PACKAGE = "plugins"

#: Every seam this registry dispatches: manifest key -> (the dict provider.py exports, its name in the log). The scan,
#: the loader and the reset all read this; a new seam is one row plus its own get_/build_/known_ functions.
SEAMS: Dict[str, tuple] = {
    "provides": ("PROVIDERS", "LLM provider"),
    "provides_batch": ("BATCH_BACKENDS", "Batch backend"),
    "provides_tts": ("TTS_PROVIDERS", "TTS provider"),
    "provides_decisions": ("DECISION_PROVIDERS", "Decisions provider"),
    "provides_image": ("IMAGE_PROVIDERS", "Image provider"),
}

_lock = threading.RLock()
#: manifest key -> {served name: plugin dir name}, and the same shape for the factories a loaded plugin exported.
#: Filled in place and never rebound: whoever holds one of these dicts must not read a previous scan's state.
_owners: Dict[str, Dict[str, str]] = {key: {} for key in SEAMS}
_exports: Dict[str, Dict[str, Callable]] = {key: {} for key in SEAMS}
#: Whether the scan has run.
_scanned = False
#: provider name -> endpoint its factory defaults to (manifest
#: `default_base_url`). Only providers that HAVE a default appear.
_default_base_urls: Dict[str, str] = {}


class ProviderNotFoundError(ValueError):
    """No plugin's manifest declares the requested provider."""


def _plugins_root() -> Path:
    """The plugins package directory: where the import system finds it, else beside the agent_system package or under
    the working directory, for a checkout whose src/ is not on the path yet. That src/ then goes on sys.path, so that a
    later import yields the same modules, not second copies with classes of their own."""
    # sys.modules first: plugins/discovery.py registers a hand-built module under this name, and find_spec raises
    # ValueError for one whose __spec__ is None instead of searching. Its __path__ is the directory wanted here.
    module = sys.modules.get(PLUGIN_PACKAGE)
    search = getattr(module, "__path__", None)
    if search is None:
        try:
            spec = importlib.util.find_spec(PLUGIN_PACKAGE)
        except ValueError:
            spec = None  # in sys.modules, but not a package
        search = spec.submodule_search_locations if spec else None
    if search:
        return Path(next(iter(search)))
    src = Path(__file__).resolve().parents[2]
    for cand in (src / PLUGIN_PACKAGE, Path.cwd() / "src" / PLUGIN_PACKAGE):
        if cand.is_dir():
            parent = str(cand.parent)
            if parent not in sys.path:
                sys.path.insert(0, parent)
            return cand
    raise ProviderNotFoundError(
        f"LLM provider plugin root '{PLUGIN_PACKAGE}' not found "
        f"(looked via import system, {src / PLUGIN_PACKAGE}, and CWD)")


def _read_manifest(plugin_dir: Path) -> Dict:
    """The [plugin] table of one plugin.toml; {} when absent/unreadable. A function of its own, so that a test can
    replace it. Config validation gets here: nothing on this way may import a tool or web runtime."""
    return read_manifest_table(plugin_dir)


def _scan_manifests() -> None:
    """Read every plugins/*/plugin.toml once per process (the type in the manifest says which are providers); imports
    nothing, because config validation calls this."""
    global _scanned
    if _scanned:
        return

    # Published at the end only: after a manifest that raises, a half-filled table would make the next attempt report
    # plugins as colliding with themselves.
    owners: Dict[str, Dict[str, str]] = {key: {} for key in SEAMS}
    base_urls: Dict[str, str] = {}

    def claim(seam: Dict[str, str], names, kind: str, plugin: str) -> None:
        """The first manifest wins a name, and the log says so: the order is the alphabet's, and the other plugin would
        just seem to do nothing."""
        for name in names or []:
            if name in seam:
                logger.warning(
                    "%s '%s' declared by both %s and %s — keeping %s",
                    kind, name, seam[name], plugin, seam[name])
                continue
            seam[name] = plugin

    for plugin_dir in sorted(_plugins_root().iterdir()):
        if not plugin_dir.is_dir():
            continue
        meta = _read_manifest(plugin_dir)
        if "llm-provider" not in (meta.get("type") or []):
            continue
        for key, (_attr, label) in SEAMS.items():
            claim(owners[key], meta.get(key), label, plugin_dir.name)
        mapping = meta.get("default_base_url")
        if isinstance(mapping, dict):
            base_urls.update({str(k): str(v) for k, v in mapping.items()})
        elif mapping is not None:
            logger.warning(
                "%s: default_base_url must be a table, got %s — ignored",
                plugin_dir.name, type(mapping).__name__)
    for key in SEAMS:
        _owners[key].clear()
        _owners[key].update(owners[key])
    _default_base_urls.clear()
    _default_base_urls.update(base_urls)
    _scanned = True
    logger.debug("LLM provider manifests: %s", _owners)


def _load_plugin(dir_name: str) -> None:
    """Import one plugin's entrypoint module and take over its factories.

    Only names its manifest declares are taken over: an undeclared export
    could claim a name another plugin owns, and the load order would decide
    which one wins.
    """
    module = importlib.import_module(f"{PLUGIN_PACKAGE}.{dir_name}.provider")
    for key, (attr, _label) in SEAMS.items():
        for name, factory in (getattr(module, attr, None) or {}).items():
            if _owners[key].get(name) != dir_name:
                continue
            _exports[key].setdefault(name, factory)


def _factory(key: str, name: str, noun: str,
             unknown: Optional[str]) -> Optional[Callable]:
    """The factory one seam's plugin exports for ``name``, importing that plugin on first use.

    The one lookup behind the ``get_...`` functions. ``key`` is the seam's manifest
    key; ``noun`` names the seam in the import and export errors ("TTS
    provider"); ``unknown`` starts the error for a name no manifest declares
    ("Unknown TTS provider") -- or is None, and such a name returns None,
    which is what the batch seam's callers expect (they log a skip).
    """
    with _lock:
        factory = _exports[key].get(name)
        if factory is not None:
            return factory
        _scan_manifests()
        dir_name = _owners[key].get(name)
        if dir_name is None:
            if unknown is None:
                return None
            known = sorted(_owners[key])
            raise ProviderNotFoundError(
                f"{unknown}: {name} (known: {', '.join(known)})")
        try:
            _load_plugin(dir_name)
        except ImportError as e:
            raise ImportError(
                f"LLM provider plugin '{dir_name}' failed to import for "
                f"{noun} '{name}' — are its plugin.toml "
                f"dependencies installed? ({e})") from e
        factory = _exports[key].get(name)
        if factory is None:
            # Not None, also on the batch seam: there it means that nobody declares the name, and the operator would
            # look for a typo in the config.
            raise ProviderNotFoundError(
                f"Plugin '{dir_name}' declares {noun} '{name}' in its "
                f"manifest but its {SEAMS[key][0]} dict does not export it")
        return factory


def _construct(factory: Callable, cfg, key: str, noun: str, **kwargs):
    """``factory(cfg, **kwargs)``; an ImportError on the way names the plugin. ``key`` and ``noun`` as for _factory."""
    try:
        return factory(cfg, **kwargs)
    except ImportError as e:
        # The clients import their SDK in the constructor, so a missing one shows here and not at the plugin's import.
        # ImportError, not only ModuleNotFoundError: a compiled extension that does not load raises the parent.
        dir_name = _owners[key].get(cfg.provider, "?")
        raise ImportError(
            f"LLM provider plugin '{dir_name}' failed while building "
            f"{noun} '{cfg.provider}' — are its plugin.toml dependencies "
            f"installed? ({e})") from e


def get_provider(provider: str) -> ProviderFactory:
    # Never None: an undeclared name raises.
    return cast(ProviderFactory, _factory(
        "provides", provider, "provider", unknown="Unknown LLM provider"))


def get_batch_backend(batch_provider: str) -> Optional[BatchBackendFactory]:
    """Batch backend factory for one provider, or None if none is declared."""
    return _factory("provides_batch", batch_provider, "batch provider", unknown=None)


def get_tts_provider(tts_provider: str) -> Callable:
    """TTS factory for one provider name (manifest key ``provides_tts``)."""
    return cast(Callable, _factory(
        "provides_tts", tts_provider, "TTS provider", unknown="Unknown TTS provider"))


def ssl_option(factory: Callable, ssl_verify: Optional[bool]) -> dict:
    """``ssl_verify`` for a speech, decisions or batch factory that takes it. A plugin's ``factory(cfg)`` is a valid
    one; its client then keeps its own default, the check."""
    parameters = inspect.signature(factory).parameters.values()
    takes = any(p.name == "ssl_verify" or p.kind is p.VAR_KEYWORD for p in parameters)
    return {"ssl_verify": ssl_verify} if takes else {}


def build_tts_client(cfg, ssl_verify: Optional[bool] = None) -> "TTSClient":
    """Build the TTS client for a TTSModelConfig; ValueError for voice settings its provider would ignore."""
    factory = get_tts_provider(cfg.provider)
    client = _construct(factory, cfg, "provides_tts", "TTS provider", **ssl_option(factory, ssl_verify))
    if getattr(cfg, "voice_settings", None) and not client.supports_voice_settings:
        raise ValueError(f"TTS provider {cfg.provider!r} has no voice settings -- "
                         f"voice_settings={cfg.voice_settings} would not be applied")
    return client


def known_tts_providers() -> frozenset:
    """TTS provider names any plugin manifest declares — no imports happen."""
    with _lock:
        _scan_manifests()
        return frozenset(_owners["provides_tts"])


def get_decisions_provider(decisions_provider: str) -> Callable:
    """Decisions factory for one provider (manifest key ``provides_decisions``)."""
    return cast(Callable, _factory(
        "provides_decisions", decisions_provider, "decisions provider",
        unknown="Unknown decisions provider"))


def build_decisions_client(cfg, ssl_verify: Optional[bool] = None):
    """Build the client for a DecisionModelConfig."""
    factory = get_decisions_provider(cfg.provider)
    return _construct(factory, cfg, "provides_decisions", "decisions provider", **ssl_option(factory, ssl_verify))


def known_decisions_providers() -> frozenset:
    """Decisions provider names any manifest declares — no imports happen."""
    with _lock:
        _scan_manifests()
        return frozenset(_owners["provides_decisions"])


def get_image_provider(image_provider: str) -> Callable:
    """Image generation factory for one provider (manifest key ``provides_image``)."""
    return cast(Callable, _factory(
        "provides_image", image_provider, "image provider",
        unknown="Unknown image provider"))


def build_image_client(cfg, ssl_verify: Optional[bool] = None) -> "ImageClient":
    """Build the client for an ImageModelConfig."""
    return _construct(get_image_provider(cfg.provider), cfg,
                      "provides_image", "image provider", ssl_verify=ssl_verify)


def known_image_providers() -> frozenset:
    """Image provider names any plugin manifest declares — no imports happen."""
    with _lock:
        _scan_manifests()
        return frozenset(_owners["provides_image"])


def known_batch_providers() -> frozenset:
    """Batch provider names any plugin manifest declares (``provides_batch``)."""
    with _lock:
        _scan_manifests()
        return frozenset(_owners["provides_batch"])


def default_base_url(provider: str) -> Optional[str]:
    """Endpoint a provider uses when the model entry names none.

    Declared per provider in the manifests::

        default_base_url = { openai_responses = "https://openrouter.ai/api/v1" }

    For the question whether a model without a base_url talks to OpenRouter. The
    factory applies its own default; the two have to agree.
    """
    with _lock:
        _scan_manifests()
        return _default_base_urls.get(provider)


def batch_client_provider(batch_provider: str) -> str:
    """The provider that builds the client of a ``provider: batch`` model: the batch provider's own name, since every
    client plugin brings its batch backend under it. ProviderNotFoundError for a name no manifest declares."""
    with _lock:
        _scan_manifests()
        if batch_provider not in _owners["provides_batch"]:
            known = sorted(_owners["provides_batch"])
            raise ProviderNotFoundError(
                f"Unknown batch_provider: {batch_provider} — no plugin under "
                f"src/plugins declares it via provides_batch "
                f"(known: {', '.join(known)})")
        return batch_provider


def known_providers() -> frozenset:
    """Provider names any plugin manifest declares — no imports happen.

    What `provider:` in a model entry may say
    (LLMSystemConfig._providers_must_exist_as_plugins).
    """
    with _lock:
        _scan_manifests()
        return frozenset(_owners["provides"])


def build_client(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> "LLMClient":
    """Build the client for a RESOLVED model config — the one construction seam."""
    logger.debug(
        "build_client provider=%s model=%s api_key_set=%s base_url=%s",
        cfg.provider, cfg.model, bool(cfg.api_key), cfg.base_url)
    client = _construct(get_provider(cfg.provider), cfg, "provides", "provider",
                        ssl_verify=ssl_verify)
    # Read by the agent loop, not by the client: set here, once for every provider
    client.rate_limit_retry_seconds = cfg.rate_limit_retry_seconds
    # Read by whoever judges whether a paused session's prefix is still cached (context_engineer). Markers that ask
    # for a longer ttl (prompt_cache_ttl: long) count, or a warm prefix would be compacted as cold.
    client.prompt_cache_ttl_minutes = cache_life_minutes(
        cfg, sends_anthropic_markers=getattr(client, "sends_anthropic_markers", False) is True)
    return client


def reset_for_tests() -> None:
    """Drop all cached scan/import state (test isolation)."""
    global _scanned
    with _lock:
        _scanned = False
        _default_base_urls.clear()
        for key in SEAMS:
            _owners[key].clear()
            _exports[key].clear()
