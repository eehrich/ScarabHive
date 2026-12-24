"""Tests for the OpenAI Responses client (native item round-tripping).

Core invariant: the model's output items are stored VERBATIM in a
reasoning_details block and reproduced exactly on the next request -- no
reconstruction, no bridging loss (the cause of the encrypted-reasoning 400s
on the Chat Completions route).
"""
from __future__ import annotations

import pytest

from agent_system.llm.capabilities import ModelCapabilities
from agent_system.llm.models import (
    AudioContent,
    ChatMessage,
    ImageContent,
    ImageSource,
    TextContent,
)
from agent_system.utils.reasoning_artifacts import RESPONSES_ITEMS_FORMAT
from plugins.llm_openai_compat.openai_responses_client import OpenAIResponsesClient


def _client(**kw):
    defaults = dict(
        model="openai/gpt-5.6-terra",
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        thinking_level="max",
        service_tier="flex",
        provider_routing={"order": ["openai"], "allow_fallbacks": False},
    )
    defaults.update(kw)
    return OpenAIResponsesClient(**defaults)


#: A picture of one pixel.
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"


def _read(client, output: list) -> dict:
    """The assistant message *client* makes of an answer's *output*."""
    answer = client.new_answer()
    answer.take({"status": "completed", "output": output})
    return answer.result()["assistant"]


def _multimodal_client(**kw):
    """Client for a model that can actually take image+audio input
    (config shorthand ``capabilities.multimodal: true``, e.g. the
    or-gemini-flash profiles)."""
    kw.setdefault("model", "google/gemini-3.5-flash-lite")
    kw.setdefault("capabilities", ModelCapabilities(
        image_input=True, audio_input=True, video_input=True))
    return _client(**kw)


#: A tool schema with everything Gemini's function declarations reject.
NASTY_TOOL = [{"type": "function", "function": {
    "name": "f", "description": "d",
    "parameters": {"type": "object", "title": "T", "additionalProperties": False,
                   "properties": {"x": {"type": "string", "default": "a", "format": "id"},
                                  "y": {"oneOf": [{"type": "string"}]}}}}}]


SAMPLE_OUTPUT = [
    {"type": "reasoning", "id": "rs_abc", "status": "completed",
     "encrypted_content": "BLOB", "format": "openai-responses-api",
     "summary": [{"type": "summary_text", "text": "thinking about it"}]},
    {"type": "function_call", "id": "fc_1", "call_id": "call_1",
     "name": "get_value", "arguments": '{"name": "alpha"}'},
    {"type": "function_call", "id": "fc_2", "call_id": "call_2",
     "name": "get_value", "arguments": '{"name": "beta"}'},
]


class TestExtractVerbatimItems:
    """The message validator merges consecutive assistant messages, so one can carry several blocks of items."""

    def test_collects_items_from_all_matching_blocks_in_order(self):
        c = _client()
        msg = {"role": "assistant", "tool_calls": [{"id": "call_2"}], "reasoning_details": [
            {"format": RESPONSES_ITEMS_FORMAT, "model": c.model,
             "items": [{"type": "reasoning", "id": "rs_1"}]},
            {"format": RESPONSES_ITEMS_FORMAT, "model": c.model,
             "items": [{"type": "function_call", "id": "fc_2",
                        "call_id": "call_2", "name": "f", "arguments": "{}"}]},
        ]}
        items = c._extract_verbatim_items(msg)
        assert [i["id"] for i in items] == ["rs_1", "fc_2"]

    def test_a_foreign_block_makes_the_whole_message_foreign(self):
        """A merged message replayed in part lost the foreign half's calls and kept their outputs:
        rebuilt from content/tool_calls instead."""
        c = _client()
        msg = {"role": "assistant", "reasoning_details": [
            {"format": RESPONSES_ITEMS_FORMAT, "model": "other/model",
             "items": [{"type": "reasoning", "id": "rs_foreign"}]},
            {"format": RESPONSES_ITEMS_FORMAT, "model": c.model,
             "items": [{"type": "reasoning", "id": "rs_ours"}]},
        ]}
        assert c._extract_verbatim_items(msg) is None

    def test_no_matching_block_returns_none(self):
        c = _client()
        assert c._extract_verbatim_items(
            {"role": "assistant", "reasoning_details": []}) is None


def _own_turn(model: str, rs_id: str, call_id: str) -> dict:
    """An assistant turn as THIS client stored it: verbatim items + tool_calls."""
    return {
        "role": "assistant", "content": "",
        "tool_calls": [{"id": call_id, "type": "function",
                        "function": {"name": "f", "arguments": "{}"}}],
        "reasoning_details": [{
            "type": "reasoning.responses_items", "format": RESPONSES_ITEMS_FORMAT,
            "index": 0, "model": model,
            "items": [{"type": "reasoning", "id": rs_id, "encrypted_content": "BLOB"},
                      {"type": "function_call", "id": "fc_" + call_id,
                       "call_id": call_id, "name": "f", "arguments": "{}"}]}],
    }


def _history(model: str) -> list:
    return [
        {"role": "user", "content": "los"},
        _own_turn(model, "rs_1", "call_1"),
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        _own_turn(model, "rs_2", "call_2"),
        {"role": "tool", "tool_call_id": "call_2", "content": "ok"},
    ]


class TestReasoningDetailsMode:
    """The declared round-trip mode decides HOW MANY own turns repeat their
    items verbatim. A turn that may not is rebuilt from content/tool_calls,
    like foreign history."""

    @staticmethod
    def _sent(mode=None):
        c = _client(reasoning_details_mode=mode) if mode else _client()
        items = c._messages_to_input(_history(c.model))
        return ([i["id"] for i in items if i.get("type") == "reasoning"],
                [i["call_id"] for i in items if i.get("type") == "function_call"])

    def test_default_replays_every_own_turn(self):
        """This route's default is keep_all: the encrypted chain must have no
        gap, and the cached prefix stays byte-identical."""
        assert self._sent() == (["rs_1", "rs_2"], ["call_1", "call_2"])

    def test_keep_all_is_the_same_declared(self):
        assert self._sent("keep_all") == (["rs_1", "rs_2"], ["call_1", "call_2"])

    def test_keep_last_drops_the_earlier_reasoning_but_not_the_call(self):
        """The older turn loses its reasoning items but keeps its
        function_call -- otherwise the matching tool result would dangle
        (HTTP 400)."""
        assert self._sent("keep_last") == (["rs_2"], ["call_1", "call_2"])

    def test_strip_sends_no_reasoning_at_all(self):
        assert self._sent("strip") == ([], ["call_1", "call_2"])

    def test_an_undeclared_mode_fails_at_construction(self):
        with pytest.raises(ValueError, match="reasoning_details_mode"):
            _client(reasoning_details_mode="keep_first")


class TestTheStoredTurn:
    def test_tool_calls_and_verbatim_block(self):
        c = _client()
        a = _read(c, SAMPLE_OUTPUT)
        assert [t["id"] for t in a["tool_calls"]] == ["call_1", "call_2"]
        assert a["tool_calls"][0]["function"]["name"] == "get_value"
        # The verbatim block carries ALL output items unchanged
        blocks = a["reasoning_details"]
        assert len(blocks) == 1 and blocks[0]["format"] == RESPONSES_ITEMS_FORMAT
        assert blocks[0]["items"] == SAMPLE_OUTPUT
        # The thinking is NOT copied onto the message: the verbatim items above
        # already carry it, and keeping both stored every thought twice.
        from agent_system.utils.reasoning_artifacts import thinking_text
        assert "reasoning_content" not in a
        assert thinking_text(a) == "thinking about it"

    def test_message_content_extracted(self):
        c = _client()
        out = [{"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": "Hallo "},
            {"type": "output_text", "text": "Welt"}]}]
        a = _read(c, out)
        assert a["content"] == "Hallo Welt"

class TestMessagesToInput:
    def test_verbatim_round_trip(self):
        """format_response -> ChatMessage -> _messages_to_input reproduces the
        output items exactly (the core invariant)."""
        c = _client()
        assistant = _read(c, SAMPLE_OUTPUT)
        msg = ChatMessage(**assistant)
        items = c._messages_to_input([
            ChatMessage(role="user", content="hi"), msg,
            ChatMessage(role="tool", content="42", tool_call_id="call_1"),
            ChatMessage(role="tool", content="43", tool_call_id="call_2"),
        ])
        assert items[0] == {"type": "message", "role": "user", "content": "hi"}
        assert items[1:4] == SAMPLE_OUTPUT                      # verbatim!
        assert items[4] == {"type": "function_call_output", "call_id": "call_1", "output": "42"}
        assert items[5] == {"type": "function_call_output", "call_id": "call_2", "output": "43"}

    def test_verbatim_block_suppresses_reconstruction(self):
        """A message with a verbatim block must NOT additionally serialize
        content/tool_calls (they would duplicate the contained items)."""
        c = _client()
        assistant = _read(c, SAMPLE_OUTPUT)
        assistant["content"] = "sichtbarer text"
        items = c._messages_to_input([ChatMessage(**assistant)])
        assert items == SAMPLE_OUTPUT

    def test_verbatim_replay_takes_arguments_from_tool_calls(self):
        """The block keeps the model's RAW arguments, tool_calls the copy
        history_safe_tool_calls repaired. The raw string used to be replayed:
        every later request came back invalid_prompt until a fallback model
        rebuilt the turn from tool_calls (server, 2026-09-10)."""
        c = _client()
        broken = '{"doc": "synopsis", "content": "abc"'
        repaired = '{"doc": "synopsis", "content": "abc"}'
        output = [
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "X"},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1",
             "name": "f", "arguments": broken},
        ]
        assistant = _read(c, output)
        assistant["tool_calls"][0]["function"]["arguments"] = repaired
        items = c._messages_to_input([ChatMessage(**assistant)])
        assert [i["type"] for i in items] == ["reasoning", "function_call"]  # still verbatim
        assert items[1]["arguments"] == repaired
        assert output[1]["arguments"] == broken  # stored block untouched

    @pytest.mark.parametrize("base_url, asked", [("https://api.openai.com/v1", True),
                                                 ("https://openrouter.ai/api/v1", False)])
    def test_openai_direct_asks_for_the_encrypted_reasoning(self, base_url, asked):
        """With store=False OpenAI returns the reasoning only when asked; the
        next tool step replayed an item it could not find (OpenRouter adds it)."""
        p = _client(base_url=base_url)._build_payload([ChatMessage(role="user", content="hi")], None)
        assert ("include" in p) is asked
        if asked:
            assert p["include"] == ["reasoning.encrypted_content"]

    @pytest.mark.parametrize("base_url, replayed", [("https://api.openai.com/v1", ["function_call"]),
                                                    ("https://openrouter.ai/api/v1", ["reasoning", "function_call"])])
    def test_a_reasoning_item_without_its_payload_stays_home_at_openai(self, base_url, replayed):
        """OpenAI answers such an item with 400 "Item with id 'rs_…' not found";
        OpenRouter's text-only reasoning (DeepSeek) is wanted back."""
        c = _client(base_url=base_url)
        output = [{"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "t"}]},
                  {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f", "arguments": "{}"}]
        assistant = _read(c, output)
        items = c._messages_to_input([ChatMessage(**assistant)])
        assert [i["type"] for i in items] == replayed

    def test_foreign_history_reconstructed_without_artifacts(self):
        """Chat-route sessions (openai-responses-v1 blocks) and Gemini blocks
        are ignored -- the chain starts fresh, calls/content stay."""
        c = _client()
        msg = ChatMessage(
            role="assistant", content="txt",
            tool_calls=[{"id": "call_x", "type": "function",
                         "function": {"name": "f", "arguments": "{}"}}],
            reasoning_details=[
                {"type": "reasoning.encrypted", "format": "openai-responses-v1",
                 "id": "rs_old", "data": "X", "index": 0},
                {"type": "reasoning.encrypted", "format": "google-gemini-v1",
                 "data": "sig", "index": 0},
            ])
        items = c._messages_to_input([msg])
        types = [i["type"] for i in items]
        assert types == ["message", "function_call"]
        assert items[1]["call_id"] == "call_x"
        assert not any("rs_old" in str(i) for i in items)

    def test_system_and_multimodal_content_parts(self):
        # Vision-capable model (all openai_responses profiles run
        # capabilities.multimodal: true) — without it the guard drops the image.
        c = _multimodal_client()
        chat_parts = [
            {"type": "text", "text": "beschreibe"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}},
        ]
        items = c._messages_to_input([
            ChatMessage(role="system", content="sys"),
            {"role": "user", "content": chat_parts},
        ])
        assert items[0] == {"type": "message", "role": "system", "content": "sys"}
        parts = items[1]["content"]
        assert parts[0] == {"type": "input_text", "text": "beschreibe"}
        assert parts[1] == {"type": "input_image", "image_url": f"data:image/png;base64,{PNG}"}

    def test_tool_dict_output_serialized(self):
        c = _client()
        items = c._messages_to_input([
            {"role": "tool", "tool_call_id": "c1", "content": {"ok": True}}])
        assert items[0]["output"] == '{"ok": true}'


class TestMediaParts:
    """Media must arrive as Responses media items — NEVER as a serialized blob.

    Live find 2026-07-25 (audio-Phase-4b): ChatMessage content carries the
    PYDANTIC models (AudioContent/TextContent), which are not dicts, so every
    part fell into ``str(part)`` — the full 1.9 MB base64 went out as
    ``input_text`` ("input token count exceeds ... 1048576") and the comparator
    judged text against a stringified blob instead of listening to the clip.
    """

    def _parts(self, client, *content):
        items = client._messages_to_input([ChatMessage(role="user", content=list(content))])
        return items[0]["content"]

    def test_audio_base64_source_becomes_input_audio(self):
        c = _multimodal_client()
        parts = self._parts(
            c,
            TextContent(text="ORIGINAL: hallo"),
            AudioContent(
                source=ImageSource(type="base64", media_type="audio/mpeg", data="QUJD"),
                media_type="audio/mpeg", name="seg1.mp3"),
        )
        assert parts[0] == {"type": "input_text", "text": "ORIGINAL: hallo"}
        assert parts[1] == {"type": "input_audio",
                            "input_audio": {"data": "QUJD", "format": "mp3"}}
        assert c.dropped_media_parts == 0

    def test_audio_data_url_becomes_input_audio(self):
        c = _multimodal_client()
        parts = self._parts(c, {"type": "audio", "audio_url": "data:audio/wav;base64,QUJD"})
        assert parts[0] == {"type": "input_audio",
                            "input_audio": {"data": "QUJD", "format": "wav"}}

    def test_audio_payload_never_serialized_as_text(self):
        """Regression guard for the exact failure: the base64 must not appear
        inside any input_text part."""
        import json as _json
        c = _multimodal_client()
        blob = "A" * 5000
        parts = self._parts(c, AudioContent(
            source=ImageSource(type="base64", media_type="audio/mpeg", data=blob),
            media_type="audio/mpeg"))
        assert parts[0]["type"] == "input_audio"
        texts = _json.dumps([p for p in parts if p["type"] == "input_text"])
        assert blob[:100] not in texts

    def test_image_base64_source_becomes_data_url(self):
        c = _multimodal_client()
        parts = self._parts(c, ImageContent(
            type="image",
            source=ImageSource(type="base64", media_type="image/png", data=PNG),
            name="cover.png"))
        assert parts[0] == {"type": "input_image", "image_url": f"data:image/png;base64,{PNG}"}

    def test_image_url_shapes_become_input_image(self):
        c = _multimodal_client()
        parts = self._parts(
            c,
            {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
            {"type": "image_url", "image_url": f"data:image/png;base64,{PNG}"},
        )
        assert parts[0] == {"type": "input_image", "image_url": "https://x/y.png"}
        assert parts[1] == {"type": "input_image", "image_url": f"data:image/png;base64,{PNG}"}

    def test_unknown_part_leaves_a_note(self):
        c = _multimodal_client()
        [part] = self._parts(c, {"type": "sensor_reading", "payload": "Z" * 5000})
        assert part["type"] == "input_text"
        assert "unknown kind of content" in part["text"] and "ZZZ" not in part["text"]

    def test_capability_guard_drops_audio_for_text_only_model(self, caplog):
        """No audio_input capability => audio is DROPPED with a visible note and
        a WARNING naming the model — not embedded in any form."""
        import logging
        c = _client(model="openai/gpt-5.6-terra",
                    capabilities=ModelCapabilities(image_input=True))
        with caplog.at_level(logging.WARNING):
            parts = self._parts(c, AudioContent(
                source=ImageSource(type="base64", media_type="audio/mpeg", data="SECRET"),
                media_type="audio/mpeg", name="seg1.mp3"))
        assert parts[0]["type"] == "input_text"
        assert "audio input omitted" in parts[0]["text"]
        assert "SECRET" not in parts[0]["text"]
        assert c.dropped_media_parts == 1
        assert any("audio" in r.message and "openai/gpt-5.6-terra" in r.message
                   for r in caplog.records)

    def test_capability_guard_drops_image_without_vision(self, caplog):
        import logging
        c = _client(capabilities=ModelCapabilities(image_input=False))
        with caplog.at_level(logging.WARNING):
            parts = self._parts(c, {"type": "image_url",
                                    "image_url": "data:image/png;base64,SECRET"})
        assert parts[0]["type"] == "input_text"
        assert "image input omitted" in parts[0]["text"]
        assert "SECRET" not in parts[0]["text"]
        assert c.dropped_media_parts == 1

    def test_no_capabilities_object_drops_media(self):
        """capabilities=None (unconfigured model) must be treated as 'cannot',
        not as 'unknown, send anyway'."""
        c = _client()
        parts = self._parts(c, AudioContent(
            source=ImageSource(type="base64", media_type="audio/mpeg", data="X"),
            media_type="audio/mpeg"))
        assert parts[0]["type"] == "input_text"
        assert c.dropped_media_parts == 1

    def test_video_dropped_with_note(self):
        c = _multimodal_client()
        parts = self._parts(c, {"type": "video", "video_url": "data:video/mp4;base64,X"})
        assert parts[0]["type"] == "input_text"
        assert "video input omitted" in parts[0]["text"]

    def test_unusable_media_dropped_not_serialized(self):
        c = _multimodal_client()
        parts = self._parts(c, {"type": "audio", "name": "broken.flac"})
        assert parts[0]["type"] == "input_text"
        assert "audio input omitted" in parts[0]["text"]
        assert c.dropped_media_parts == 1

    def test_text_file_part_becomes_readable_text(self):
        c = _multimodal_client()
        parts = self._parts(c, {"type": "text_file", "name": "a.md", "content": "hi"})
        assert parts[0] == {"type": "input_text", "text": "[File: a.md]\nhi"}


class TestToolsAndPayload:
    def test_tools_converted_to_flat_format(self):
        tools = [{"type": "function", "function": {
            "name": "get_value", "description": "d", "parameters": {"type": "object"}}}]
        conv = _client()._convert_tools(tools)
        assert conv == [{"type": "function", "name": "get_value",
                         "description": "d", "parameters": {"type": "object"}}]

    def test_a_flat_tool_without_a_type_is_tagged(self):
        """The "already flat" branch took the caller at its word and passed a
        tool on without a discriminator. The Responses API requires
        ``type`` -- found when the SDK validated the same payload in typed
        form and rejected it with ``union_tag_invalid``."""
        conv = _client()._convert_tools(
            [{"name": "f", "description": "d", "parameters": {"type": "object"}}])
        assert conv == [{"type": "function", "name": "f", "description": "d",
                         "parameters": {"type": "object"}}]

    def test_an_explicit_type_survives(self):
        """Control: the guard only sets a type where none is present -- a
        server tool (``web_search`` & co.) must not turn into a function."""
        conv = _client()._convert_tools([{"type": "web_search", "name": "s"}])
        assert conv[0]["type"] == "web_search"

    def test_the_declared_dialect_sanitizes_the_schemas(self):
        """``tool_schema_dialect: gemini_function_declarations`` strips the
        JSON Schema keywords that function declarations reject
        (additionalProperties, default, format, oneOf, title) -- as on the
        chat route."""
        import json as _json
        gem = _client(model="google/gemini-3.5-flash-lite",
                      tool_schema_dialect="gemini_function_declarations"
                      )._convert_tools(NASTY_TOOL)
        blob = _json.dumps(gem)
        for kw in ('"title"', '"default"', '"oneOf"', '"additionalProperties"', '"format"'):
            assert kw not in blob, f"{kw} not sanitized"

    def test_without_the_dialect_the_schema_travels_as_it_is(self):
        """Default = json_schema: the endpoint gets the schema untouched."""
        import json as _json
        gpt = _client(model="openai/gpt-5.6-terra")._convert_tools(NASTY_TOOL)
        assert '"oneOf"' in _json.dumps(gpt)

    def test_the_model_name_no_longer_decides(self):
        """The guard against sniffing model names, in both directions.

        The catalogue lists the same family as ``google/gemini-3.1-pro-preview``
        AND as the gateway alias ``~google/gemini-flash-latest``. Prefix
        detection sanitized only the first spelling -- the alias went out
        unfiltered. Now only the declared key decides."""
        import json as _json
        alias = _client(model="~google/gemini-flash-latest",
                        tool_schema_dialect="gemini_function_declarations"
                        )._convert_tools(NASTY_TOOL)
        assert '"oneOf"' not in _json.dumps(alias)
        named = _client(model="google/gemini-3.1-pro-preview")._convert_tools(NASTY_TOOL)
        assert '"oneOf"' in _json.dumps(named)

    def test_an_undeclared_dialect_fails_at_construction(self):
        with pytest.raises(ValueError, match="tool_schema_dialect"):
            _client(tool_schema_dialect="gemini")

    def test_payload_carries_config(self):
        c = _client(max_tokens=16384, parallel_tool_calls=True)
        p = c._build_payload([ChatMessage(role="user", content="hi")],
                             [{"type": "function", "function": {"name": "f", "parameters": {}}}])
        assert p["store"] is False
        assert p["reasoning"] == {"effort": "max"}
        assert p["max_output_tokens"] == 16384
        assert p["service_tier"] == "flex"
        assert p["parallel_tool_calls"] is True
        assert p["tool_choice"] == "auto"

    def test_parallel_tool_calls_none_leaves_the_field_out(self):
        """None means "leave the field out" -- not False. bool(None) would
        have sent parallel_tool_calls=false to models that should not see the
        field at all, switching off parallel tool calling."""
        p = _client(parallel_tool_calls=None)._build_payload(
            [ChatMessage(role="user", content="hi")],
            [{"type": "function", "function": {"name": "f", "parameters": {}}}])
        assert "parallel_tool_calls" not in p
        assert p["tool_choice"] == "auto"  # the rest of the tool block stays

    def test_parallel_tool_calls_false_is_still_sent(self):
        p = _client(parallel_tool_calls=False)._build_payload(
            [ChatMessage(role="user", content="hi")],
            [{"type": "function", "function": {"name": "f", "parameters": {}}}])
        assert p["parallel_tool_calls"] is False

    def test_payload_carries_safety_settings(self):
        """Previously guarded by no test — and unlike the httpx route, this
        client sends the thresholds UNCONDITIONALLY once set (httpx only when
        _is_gemini_via_openrouter). Since `turbo` moved to
        gemini-3.5-flash-lite it hangs on exactly this line: if the BLOCK_NONE
        thresholds fall out of the payload, the provider filters with its own
        defaults and fiction prose gets silently mangled."""
        c = _client(safety_settings={"HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE",
                                     "HARM_CATEGORY_HARASSMENT": "BLOCK_ONLY_HIGH"})
        p = c._build_payload([ChatMessage(role="user", content="hi")], None)
        assert p["safety_settings"] == [
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
        ]

    def test_payload_omits_safety_settings_when_unset(self):
        p = _client(safety_settings=None)._build_payload(
            [ChatMessage(role="user", content="hi")], None)
        assert "safety_settings" not in p

    def test_payload_omits_unset_options(self):
        c = _client(thinking_level=None, service_tier=None,
                    provider_routing=None, max_tokens=None)
        p = c._build_payload([ChatMessage(role="user", content="hi")], None)
        for absent in ("reasoning", "max_output_tokens", "service_tier", "provider",
                       "tools", "tool_choice", "parallel_tool_calls",
                       "prompt_cache_key"):
            assert absent not in p

    def test_payload_carries_prompt_cache_key(self):
        # GPT-5.6+: without a prompt_cache_key, no reliable cache matching
        # (measured: byte-identical prefix, cached_tokens=0).
        c = _client(prompt_cache_key="scene_planner")
        p = c._build_payload([ChatMessage(role="user", content="hi")], None)
        assert p["prompt_cache_key"] == "scene_planner"

    def test_payload_splits_cache_breakpoint_sentinel(self):
        # GPT-5.6 caches mid-prompt divergence only with explicit breakpoints
        # (experiments 2026-07-21): sentinel in the task -> input_text parts,
        # all but the last marked with prompt_cache_breakpoint.
        from agent_system.llm.cache_key import CACHE_BP_SENTINEL
        c = _client(prompt_cache_key="auto")
        task = "stabiler teil" + CACHE_BP_SENTINEL + "variabler teil"
        p = c._build_payload([ChatMessage(role="user", content=task)], None)
        parts = p["input"][0]["content"]
        assert [x["text"] for x in parts] == ["stabiler teil", "variabler teil"]
        assert parts[0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
        assert "prompt_cache_breakpoint" not in parts[1]
        # The sentinel must no longer appear anywhere in the payload
        import json as _json
        assert "CACHE_BREAKPOINT" not in _json.dumps(p)

    def test_payload_prompt_cache_key_auto_hashes_prefix(self):
        # "auto" = prefix hash (cache_key.py): same prompt -> same key,
        # early-diverging prompt (different task) -> different key.
        c = _client(prompt_cache_key="auto")
        p1 = c._build_payload([ChatMessage(role="user", content="Task A")], None)
        p2 = c._build_payload([ChatMessage(role="user", content="Task A")], None)
        p3 = c._build_payload([ChatMessage(role="user", content="Task B")], None)
        assert p1["prompt_cache_key"].startswith("auto-")
        assert p1["prompt_cache_key"] == p2["prompt_cache_key"]
        assert p1["prompt_cache_key"] != p3["prompt_cache_key"]


class TestRegistryDispatch:
    def test_provider_dispatch(self):
        from agent_system.config.models import LLMModelConfig
        from agent_system.llm import registry
        # conftest replaces registry.build_client with a fake; the original
        # is kept as _orig_build_client (fallback: unpatched directly).
        build = getattr(registry, "_orig_build_client", registry.build_client)
        c = build(LLMModelConfig(
            provider="openai_responses", model="openai/gpt-5.6-terra",
            api_key="sk-or-test", base_url="https://openrouter.ai/api/v1",
            thinking_level="max", service_tier="flex",
            provider_routing={"order": ["openai"], "allow_fallbacks": False}))
        assert isinstance(c, OpenAIResponsesClient)
        assert c.thinking_level == "max"
        assert c.provider_routing["order"] == ["openai"]

    @pytest.mark.parametrize("include_thoughts, level, expected", [
        (True, "low", {"effort": "low", "summary": "auto"}),
        (False, "low", {"effort": "low"}),
        (True, "none", {"effort": "none"}),
    ])
    def test_include_thoughts_asks_for_the_summary(self, include_thoughts, level, expected):
        """OpenAI models return their reasoning only encrypted unless a summary
        is asked for; include_thoughts was dropped at the factory."""
        from agent_system.config.models import LLMModelConfig
        from agent_system.llm import registry
        build = getattr(registry, "_orig_build_client", registry.build_client)
        c = build(LLMModelConfig(
            provider="openai_responses", model="openai/gpt-x", api_key="sk-or-test",
            base_url="https://openrouter.ai/api/v1", thinking_level=level, include_thoughts=include_thoughts))
        p = c._build_payload([ChatMessage(role="user", content="hi")], None)
        assert p["reasoning"] == expected


class TestRdOrphanedHandling:
    def test_orphaned_message_not_replayed_verbatim(self):
        """Review finding (major): after a history mutation,
        invalidate_reasoning_artifacts flags the last assistant message with
        rd_orphaned and KEEPS its block -- a verbatim replay would then be a
        partial chain (predecessor stripped) -> verify 400. Orphaned messages
        must be rebuilt from content/tool_calls."""
        c = _client()
        assistant = _read(c, SAMPLE_OUTPUT)
        msg = ChatMessage(**assistant)
        msg.rd_orphaned = True
        items = c._messages_to_input([msg])
        types = [i["type"] for i in items]
        assert "reasoning" not in types            # no verbatim replay
        assert types == ["function_call", "function_call"]
        assert [i["call_id"] for i in items] == ["call_1", "call_2"]

    def test_invalidation_integration(self):
        """End to end with the real invalidation infrastructure: the older
        message is stripped, the last one flagged -> the input contains NO
        reasoning items."""
        from agent_system.utils.reasoning_artifacts import invalidate_reasoning_artifacts
        c = _client()
        a1 = ChatMessage(**_read(c, SAMPLE_OUTPUT))
        a2 = ChatMessage(**_read(c, SAMPLE_OUTPUT))
        msgs = [ChatMessage(role="user", content="hi"), a1,
                ChatMessage(role="tool", content="r", tool_call_id="call_1"), a2]
        invalidate_reasoning_artifacts(msgs)
        items = c._messages_to_input(msgs)
        assert all(i["type"] != "reasoning" for i in items)


class TestVerbatimReplayIsModelBound:
    """Every model on this route writes the same format tag, but the encrypted
    payload only verifies against the model that produced it. So the block
    records its model and the replay checks it — otherwise a mid-run switch
    (escalation, fallback, continued session) replays foreign items and the
    gateway rejects the turn."""

    def test_the_producing_model_is_recorded(self):
        assistant = _read(_client(model="A"), SAMPLE_OUTPUT)
        assert assistant["reasoning_details"][0]["model"] == "A"

    def test_the_same_model_replays_verbatim(self):
        c = _client(model="A")
        msg = ChatMessage(**_read(c, SAMPLE_OUTPUT))
        assert [i["type"] for i in c._messages_to_input([msg])][0] == "reasoning"

    def test_another_model_does_not(self):
        producer = _client(model="A")
        msg = ChatMessage(**_read(producer, SAMPLE_OUTPUT))
        items = _client(model="B")._messages_to_input([msg])
        assert all(i["type"] != "reasoning" for i in items), \
            "foreign reasoning replayed — this is the payload the gateway rejects"
        assert [i["call_id"] for i in items] == ["call_1", "call_2"], \
            "the turn itself must survive; only the artifacts are foreign"

    def test_a_block_without_a_model_counts_as_foreign(self):
        """Legacy sessions (written before the model was recorded) restart the
        chain instead of gambling on the payload matching."""
        c = _client(model="A")
        msg = ChatMessage(**_read(c, SAMPLE_OUTPUT))
        msg.reasoning_details[0].pop("model")
        assert all(i["type"] != "reasoning" for i in c._messages_to_input([msg]))


def _iter_all_parts(payload):
    """Yield every content part dict across all input items of a payload."""
    for item in payload.get("input", []):
        content = item.get("content") if isinstance(item, dict) else None
        if isinstance(content, list):
            yield from (p for p in content if isinstance(p, dict))


class TestClaudeCacheControl:
    """Claude on the Responses API: one top-level cache_control, nothing on
    the parts. The GPT breakpoint path stays untouched.

    Measured 2026-09-22 against OpenRouter (claude-haiku-4.5, the same ~15.6k
    token request twice): cache_control on an input_text part, on the message
    item, on a tool or with a ttl -> the second call read 0 cached tokens;
    top-level -> 15,628. These tests pin the payload; the cache itself is
    only visible live.
    """

    CONVERSATION = [
        ChatMessage(role="system", content="SYS"),
        ChatMessage(role="user", content="Q1"),
        ChatMessage(role="assistant", content="A1"),
        ChatMessage(role="user", content="Q2"),
    ]
    TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {}}}]

    def _claude(self, mode):
        return _client(model="~anthropic/claude-sonnet-latest",
                       prompt_cache_marker_style="anthropic", prompt_cache_mode=mode)

    def test_a_conversation_is_cached_at_the_top_only(self):
        p = self._claude("multi_turn")._build_payload(self.CONVERSATION, self.TOOLS)
        assert p["cache_control"] == {"type": "ephemeral"}
        assert all("cache_control" not in part and "prompt_cache_breakpoint" not in part
                   for part in _iter_all_parts(p))
        assert all("cache_control" not in t for t in p["tools"])

    def test_a_tool_loop_counts_as_a_conversation(self):
        """A tool loop replays function_call items that carry no role; the
        history is read from the ChatMessages, so auto still caches."""
        msgs = [ChatMessage(role="system", content="SYS"), ChatMessage(role="user", content="Q"),
                ChatMessage(role="assistant", content="",
                            tool_calls=[{"id": "c1", "type": "function",
                                         "function": {"name": "f", "arguments": "{}"}}]),
                ChatMessage(role="tool", content="R", tool_call_id="c1")]
        p = self._claude("auto")._build_payload(msgs, self.TOOLS)
        assert p["cache_control"] == {"type": "ephemeral"}

    def test_auto_without_history_and_one_shot_stay_uncached(self):
        """The top-level marker caches the whole prompt; a single call would
        pay the write surcharge for nothing."""
        first = self.CONVERSATION[:2]
        assert "cache_control" not in self._claude("auto")._build_payload(first, None)
        assert "cache_control" not in self._claude("one_shot")._build_payload(self.CONVERSATION, None)

    def test_a_non_claude_model_is_left_alone(self):
        c = _client(prompt_cache_mode="multi_turn")   # openai/gpt-5.6-terra
        p = c._build_payload(self.CONVERSATION, None)
        assert "cache_control" not in p
        assert all("cache_control" not in part for part in _iter_all_parts(p))

    def test_gpt_default_uses_breakpoints_not_cache_control(self):
        c = _client(prompt_cache_key="auto", prompt_cache_mode="task_sequence")
        task = "STATIC\n<<<CACHE_BREAKPOINT>>>\nAPPEND\n<<<CACHE_BREAKPOINT>>>\nVOLATILE"
        p = c._build_payload([ChatMessage(role="user", content=task)], None)
        parts = list(_iter_all_parts(p))
        assert any("prompt_cache_breakpoint" in part for part in parts)
        assert all("cache_control" not in part for part in parts)

    def test_claude_strips_the_breakpoint_sentinels(self):
        task = "A\n<<<CACHE_BREAKPOINT>>>\nB"
        for mode in ("multi_turn", "one_shot"):
            p = self._claude(mode)._build_payload([ChatMessage(role="user", content=task)], None)
            texts = [part.get("text", "") for part in _iter_all_parts(p)]
            texts += [i["content"] for i in p["input"] if isinstance(i.get("content"), str)]
            assert texts and all("<<<CACHE_BREAKPOINT>>>" not in t for t in texts)
