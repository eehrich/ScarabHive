"""llm_router: what reaches the other model, and what comes back as the tool's answer."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent_system.config.models import LLMModelConfig, LLMProfile, LLMSystemConfig, NetworkConfig, ToolServerConfig
from agent_system.core.cancellation import CancellationToken
from agent_system.hooks import get_hook_registry
from agent_system.llm.models import LLMClient
from plugins.llm_router.server import LLMRouterServer

CONFIG = SimpleNamespace(
    network=None, plugins=None,
    llm_system=SimpleNamespace(
        profiles={"fast": LLMProfile(model_ref="small", description="Everyday work"), "lost": LLMProfile(model_ref="gone")},
        models={"small": LLMModelConfig(provider="openai_httpx", model="some/model")}))


def _answer(text="ok", **more):
    return {"assistant": {"role": "assistant", "content": text}, "finish_reason": "stop", **more}


@pytest.fixture
def router(mock_system_config, monkeypatch):
    """The server, its client replaced; ``ask`` calls the chat tool."""
    mock_system_config.llm_system = CONFIG.llm_system
    server = LLMRouterServer("llm_router", mock_system_config, ToolServerConfig(type="llm_router", enabled=True))
    client = AsyncMock(model="some/model")
    client.chat_tools.return_value = _answer()
    monkeypatch.setattr(server, "_make_client", lambda profile: client)
    status = AsyncMock()

    async def ask(**arguments):
        return await server.call("llm_router_chat", {"profile": "fast", "_status": status, **arguments})
    return SimpleNamespace(server=server, client=client, status=status, ask=ask)


def test_the_schema_offers_the_configured_profiles(router):
    tools = {tool["function"]["name"]: tool["function"]["parameters"] for tool in router.server.get_tools()}
    assert set(tools) == {"llm_router_chat", "llm_router_list_profiles"}
    assert tools["llm_router_chat"]["properties"]["profile"]["enum"] == ["fast", "lost"]


async def test_the_profiles_are_listed_with_their_models(router):
    result = await router.server.call("llm_router_list_profiles", {"_status": AsyncMock()})
    assert result == {"total_count": 2, "profiles": {
        "fast": {"description": "Everyday work", "model_ref": "small", "provider": "openai_httpx", "model": "some/model"},
        "lost": {"description": None, "model_ref": "gone", "provider": "unknown", "model": "gone"}}}


# ------------------------------------------------------------------- arguments

async def test_a_message_is_answered(router):
    assert await router.ask(message="hi", messages=None) == {
        "content": "ok", "profile": "fast", "provider": "openai_httpx", "model": "some/model"}
    [sent], tools = router.client.chat_tools.call_args.args
    assert (sent.role, sent.content, tools) == ("user", "hi", [])
    router.client.close.assert_awaited_once()


async def test_text_parts_are_one_text(router):
    await router.ask(messages=[{"role": "system", "content": "Be\x00 brief."}, {"role": "user", "content": [
        {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}])
    assert [(m.role, m.content) for m in router.client.chat_tools.call_args.args[0]] == [
        ("system", "Be brief."), ("user", "a\nb")]


async def test_only_role_and_text_of_a_message_are_taken(router):
    """The calling model writes them: a path in another field would send any file of the machine."""
    await router.ask(messages=[{"role": "user", "content": "hi", "name": "x", "tool_call_id": "1", "multimodal_content": [
        {"type": "audio", "path": "config/secrets.env", "mime_type": "text/plain"}]}])
    [sent] = router.client.chat_tools.call_args.args[0]
    assert sent.model_dump(exclude_defaults=True) == {"role": "user", "content": "hi"}


@pytest.mark.parametrize("messages", [
    "plain text", ["plain text"], [{"content": "no role"}], [{"role": "tool", "content": "x"}], [{"role": "user"}],
    [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]}],
    [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "audio", "path": "x"}]}],
    [{"role": "user", "content": [{"type": "image", "text": "a picture", "path": "x"}]}],
])
async def test_what_is_no_message_is_said(router, messages):
    assert "{role, content}" in (await router.ask(messages=messages))["error"]
    router.client.chat_tools.assert_not_called()


@pytest.mark.parametrize("arguments, error", [
    ({}, "No message or messages provided"), ({"message": ""}, "No message or messages provided"),
    ({"message": 5}, "No message or messages provided"), ({"messages": []}, "No message or messages provided"),
    ({"message": " \n"}, "No message or messages provided"),
    ({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": ""}]}, "A message is empty"),
    ({"message": "hi", "profile": None}, "Profile parameter is required"),
])
async def test_what_is_missing_is_said(router, arguments, error):
    assert await router.ask(**arguments) == {"error": error}
    router.client.chat_tools.assert_not_called()


# --------------------------------------------------------------------- answers

@pytest.mark.parametrize("answer, reason", [
    ({"assistant": {"content": "", "error": {"message": "HTTP 500", "type": "x"}}}, "HTTP 500"),
    (_answer("half", finish_reason="content_filter", refusal="SAFETY"), "stopped by a content filter: SAFETY"),
    (_answer("", finish_reason="length"), "no text before the end (length)"),
    (_answer(""), "the model answered without text (finish_reason: stop)"),
    ({"assistant": {"content": " \n", "reasoning_content": "hm"}},
     "the model answered without text (finish_reason: None)"),
])
async def test_an_answer_that_is_none_is_an_error(router, answer, reason):
    router.client.chat_tools.return_value = answer
    assert await router.ask(message="hi") == {"error": f"Chat failed with profile 'fast': {reason}", "profile": "fast"}
    router.status.end.assert_not_awaited()


@pytest.mark.parametrize("reason, shown", [
    ("stop", None), ("length", "length"), ("incomplete_stream", "incomplete_stream")])
async def test_an_answer_that_was_cut_off_says_so(router, reason, shown):
    router.client.chat_tools.return_value = _answer("half a", finish_reason=reason)
    result = await router.ask(message="hi")
    assert (result["content"], result.get("finish_reason")) == ("half a", shown)
    [line] = router.status.end.await_args.args
    assert line.startswith("6 chars") and ("(cut off)" in line) is bool(shown)


async def test_an_error_without_words_is_named(router):
    router.client.chat_tools.side_effect = TimeoutError()
    assert (await router.ask(message="hi"))["error"] == "Chat failed with profile 'fast': TimeoutError"
    router.client.close.assert_awaited_once()


# ------------------------------------------------------------------- a cancel

async def test_a_cancel_by_the_user_is_the_tool_s_answer(router):
    """Let out of the tool, the agent server would report it as "force-cancelled"."""
    token = CancellationToken("r")

    async def cancel(*args, **kwargs):
        token.cancel()
        raise asyncio.CancelledError
    router.client.chat_tools.side_effect = cancel
    cancelled = {"error": "LLM routing request cancelled by user", "cancelled": True, "forced": False}
    assert await router.ask(message="hi", _cancellation_token=token) == cancelled
    router.status.end.assert_not_awaited()  # a cancel is no completed call
    assert await router.ask(message="hi", _cancellation_token=token) == cancelled
    assert router.client.chat_tools.await_count == 1


async def test_a_cancel_the_user_did_not_ask_for_ends_the_tool(router):
    router.client.chat_tools.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await router.ask(message="hi", _cancellation_token=CancellationToken("r"))


# --------------------------------------------------------------------- wiring

@pytest.mark.parametrize("network, verified", [
    (NetworkConfig(), True), (NetworkConfig(ssl_verify=False), False), (NetworkConfig(ssl_verify=True), True)])
def test_certificates_are_checked_unless_the_config_says_no(mock_system_config, monkeypatch, network, verified):
    built = {}
    monkeypatch.setattr("plugins.llm_router.server.create_llm_from_profile",
                        lambda config, profile, ssl_verify=None: built.update({profile: ssl_verify}))
    mock_system_config.llm_system, mock_system_config.network = CONFIG.llm_system, network
    LLMRouterServer("llm_router", mock_system_config, ToolServerConfig(type="llm_router"))._make_client("fast")
    assert built == {"fast": verified}


async def test_a_profile_that_does_not_exist_is_named(mock_system_config):
    mock_system_config.llm_system = LLMSystemConfig(profiles=CONFIG.llm_system.profiles, models=CONFIG.llm_system.models)
    server = LLMRouterServer("llm_router", mock_system_config, ToolServerConfig(type="llm_router", enabled=True))
    result = await server.call("llm_router_chat", {"profile": "none", "message": "hi", "_status": AsyncMock()})
    assert result == {"profile": "none", "error": "Chat failed with profile 'none': Failed to create LLM client for "
                                                  "profile 'none': Profile 'none' not found in LLM system profiles"}


async def test_the_call_reaches_the_hooks_without_an_agent(router, monkeypatch):
    """No agent: that is what makes the usage tracker book it, once."""
    usage, seen = {"prompt_tokens": 7, "completion_tokens": 3}, []

    class Client(LLMClient):
        model = "some/model"

        async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
            info = {"provider": "openai_httpx", "model": self.model, "url": "http://127.0.0.1:9/x"}
            await self._notify_pre_request({**info, "payload": {}})
            await self._notify_post_response({**info, "duration_ms": 1.0, "usage": usage, "finish_reason": "stop"})
            return _answer()

    async def capture(hook_type, context, **kwargs):
        seen.append((hook_type.name, context))
        return []
    monkeypatch.setattr(get_hook_registry(), "execute_hooks", capture)
    monkeypatch.setattr(router.server, "_make_client", lambda profile: Client())
    await router.ask(message="hi", _session_id="s-1", _agent=object())
    assert [name for name, _ in seen] == ["PRE_LLM_REQUEST", "POST_LLM_RESPONSE"]
    post = seen[1][1]
    assert (post.agent, post.llm_usage, post.session_id, post.llm_model) == (None, usage, "s-1", "some/model")


# ---------------------------------------------------------------- command line

def test_the_command_line_asks_a_profile_of_the_loaded_config(monkeypatch, capsys):
    import agent_system.config.settings as settings
    from plugins.llm_router import __main__ as cli

    client = AsyncMock(model="some/model")
    client.chat_tools.return_value = _answer("pong")
    monkeypatch.setattr(settings, "load_settings", lambda path=None: CONFIG)
    monkeypatch.setattr(LLMRouterServer, "_make_client", lambda self, profile: client)
    with pytest.raises(SystemExit) as end:
        cli.cli_main(["--profile", "fast", "--message", "ping"])
    assert end.value.code == 0 and client.chat_tools.call_args.args[0][0].content == "ping"
    assert "fast: openai_httpx/some/model" in (printed := capsys.readouterr().out) and "pong" in printed


def test_the_command_line_needs_a_profile(monkeypatch, capsys):
    import agent_system.config.settings as settings
    from plugins.llm_router import __main__ as cli

    monkeypatch.setattr(settings, "load_settings", lambda path=None: pytest.fail("config loaded"))
    with pytest.raises(SystemExit) as end:
        cli.cli_main(["--message", "ping"])
    assert end.value.code == 2 and "--profile" in capsys.readouterr().err
