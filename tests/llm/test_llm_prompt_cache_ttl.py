"""prompt_cache_ttl_minutes: how long a model's prompt cache probably lives, for the system to read.

The backend pin (provider_affinity_minutes) has no point past the cache's life, so an entry that sets no
window of its own pins for as long as its cache lives. Built through the real config and the real provider
factories: a route that forgets the fallback keeps the old flat 30 minutes and only shows up here.
"""
from __future__ import annotations

import pytest

from agent_system.config.settings import load_settings
from plugins.llm_openai_compat.provider import build_openai_httpx, build_openai_responses
from plugins.llm_openrouter.provider import build_openrouter_sdk

# The factories themselves: conftest swaps registry.build_client for a fake in every test.
ROUTES_WITH_THE_PIN = {"openai_httpx": build_openai_httpx, "openai_responses": build_openai_responses,
                       "openrouter_sdk": build_openrouter_sdk}


def _entries_on_a_pinning_route():
    models = load_settings().llm_system.models
    return [(name, cfg) for name, cfg in models.items() if cfg.provider in ROUTES_WITH_THE_PIN]


def test_the_config_names_a_cache_life_somewhere():
    """Without one entry setting it, every assertion below would compare None with None."""
    assert any(cfg.prompt_cache_ttl_minutes for _name, cfg in _entries_on_a_pinning_route())


@pytest.mark.parametrize("name, cfg", _entries_on_a_pinning_route(), ids=lambda value: value
                         if isinstance(value, str) else "")
def test_the_pin_lasts_as_long_as_the_cache_unless_the_entry_says_otherwise(name, cfg):
    # The entries' ${...} keys were expanded when the config loaded, at collection: a checkout
    # without secrets has none, and the pin does not depend on them.
    cfg = cfg.model_copy(update={"api_key": cfg.api_key or "sk-test"})
    expected = (cfg.provider_affinity_minutes if cfg.provider_affinity_minutes is not None
                else cfg.prompt_cache_ttl_minutes)
    assert ROUTES_WITH_THE_PIN[cfg.provider](cfg).provider_affinity_minutes == expected, name


@pytest.mark.parametrize("route", sorted(ROUTES_WITH_THE_PIN))
def test_every_route_pins_for_the_cache_life(route):
    """Each route on its own -- the real config may run none of its entries on one of them."""
    from agent_system.config.models import LLMModelConfig

    cfg = LLMModelConfig(provider=route, model="vendor/model", api_key="sk-or-test",
                         base_url="https://openrouter.ai/api/v1", prompt_cache_ttl_minutes=7)
    assert ROUTES_WITH_THE_PIN[route](cfg).provider_affinity_minutes == 7


def test_an_own_window_wins_and_zero_stays_off():
    from agent_system.config.models import LLMModelConfig
    from plugins.llm_common.model_dialects import affinity_minutes

    def entry(**fields):
        return LLMModelConfig(provider="openai_httpx", model="m", **fields)

    assert affinity_minutes(entry(prompt_cache_ttl_minutes=5), sends_anthropic_markers=False) == 5
    assert affinity_minutes(entry(prompt_cache_ttl_minutes=5, provider_affinity_minutes=12), sends_anthropic_markers=False) == 12
    assert affinity_minutes(entry(prompt_cache_ttl_minutes=5, provider_affinity_minutes=0), sends_anthropic_markers=False) == 0
    assert affinity_minutes(entry(), sends_anthropic_markers=False) is None, "neither set: the core default applies"


# --- prompt_cache_ttl: the ttl the Claude markers ask for ----------------------------------------------------

def _claude_entry(**fields):
    from agent_system.config.models import LLMModelConfig

    return LLMModelConfig(provider="openai_httpx", model="vendor/claude", api_key="sk-or-test",
                          base_url="https://openrouter.ai/api/v1", prompt_cache_ttl_minutes=5, **fields)


@pytest.mark.parametrize("fields, minutes", [
    ({"prompt_cache_marker_style": "anthropic", "prompt_cache_ttl": "long"}, 60),
    ({"prompt_cache_marker_style": "anthropic"}, 5),
    ({"prompt_cache_ttl": "long"}, 5),     # no Claude markers on this model: the ttl goes nowhere
])
def test_the_cache_lives_as_long_as_the_markers_ask_for(fields, minutes):
    """One number for everyone who reads it: context_engineer judges a paused prefix by the client's
    prompt_cache_ttl_minutes, the backend pin keeps a new run on the backend that holds the cache. Judged
    by the entry's 5 min, a warm 1 h prefix was compacted as cold and a new run left its backend."""
    from agent_system.llm import registry

    cfg = _claude_entry(**fields)
    assert registry._orig_build_client(cfg).prompt_cache_ttl_minutes == minutes
    client = build_openai_httpx(cfg)
    assert client.provider_affinity_minutes == minutes
    assert client.prompt_cache_ttl == fields.get("prompt_cache_ttl")   # its markers ask for it


@pytest.mark.parametrize("route", sorted(ROUTES_WITH_THE_PIN))
def test_the_pin_and_the_context_engineer_agree_on_every_route(route):
    """Asked for 1 h on Claude markers, only a route that stamps the ttl keeps the prefix an hour. A route that
    sends none (Responses, the SDK) pinned a new run 60 min to a backend whose cache was cold after 5, while
    the context engineer judged the same client by 5."""
    from agent_system.config.models import LLMModelConfig
    from agent_system.llm import registry

    cfg = LLMModelConfig(provider=route, model="vendor/claude", api_key="sk-or-test",
                         base_url="https://openrouter.ai/api/v1", prompt_cache_ttl_minutes=5,
                         prompt_cache_marker_style="anthropic", prompt_cache_ttl="long")
    pinned = ROUTES_WITH_THE_PIN[route](cfg).provider_affinity_minutes
    assert pinned == registry._orig_build_client(cfg).prompt_cache_ttl_minutes, route
    assert pinned == (60 if route == "openai_httpx" else 5), route


@pytest.mark.parametrize("ttl, minutes", [("long", 60), ("short", 5), (None, 5)])
def test_the_native_route_hands_the_setting_to_its_client(ttl, minutes):
    """The Anthropic API marks every request by itself: the setting has to reach the client through its
    provider, or its markers stayed at 5 min while everyone read the entry's number."""
    from agent_system.config.models import LLMModelConfig
    from agent_system.llm import registry

    cfg = LLMModelConfig(provider="anthropic", model="claude-x", api_key="k", prompt_cache_ttl_minutes=5,
                         prompt_cache_ttl=ttl)
    client = registry._orig_build_client(cfg)
    assert client.prompt_cache_ttl == ttl
    assert client.prompt_cache_ttl_minutes == minutes


def test_stamping_puts_one_ttl_on_every_marker_and_leaves_the_default_alone():
    from agent_system.llm.cache_key import stamp_cache_ttl

    tools = [{"name": "t", "cache_control": {"type": "ephemeral"}}]
    messages = [{"role": "system", "content": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}]},
                {"role": "user", "content": [{"type": "text", "text": "u"}]}]
    stamp_cache_ttl([tools, messages], "short")
    stamp_cache_ttl([tools, messages], None)
    assert '"ttl"' not in str([tools, messages]).replace("'", '"')
    stamp_cache_ttl([tools, messages], "long")
    assert tools[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert messages[0]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in messages[1]["content"][0]


@pytest.mark.parametrize("agent", ["sysadmin_agent", "skills_agent", "okf_agent"])
def test_agents_that_wait_minutes_between_calls_keep_the_claude_cache_an_hour(agent):
    """A shell command, a wait or a sleep outlasts Anthropic's default 5 min: the next call wrote the whole
    prefix again. "long" (1 h on Claude) costs 2x instead of 1.25x on the new tokens of a call only."""
    from agent_system.config.settings import get_tool_server_config

    params = get_tool_server_config(agent, load_settings()).agent_config.llm_params or {}
    assert params.get("*", {}).get("prompt_cache_ttl") == "long", agent
