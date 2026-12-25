"""What the conversation, the tools and the model entry become in the body of a Messages request."""
import json

import pytest

from agent_system.config.models import ModelCapabilitiesConfig
from agent_system.llm.cache_key import CACHE_BP_SENTINEL
from agent_system.llm.message_roles import NOTE_CLOSE, NOTE_OPEN
from agent_system.llm.models import ChatMessage, MultimodalToolContent
from agent_system.llm.structured_output import JSON_OBJECT, ResponseFormat, StructuredOutputUnsupported
from agent_system.utils.reasoning_artifacts import invalidate_reasoning_artifacts
from plugins.llm_anthropic import thinking_layout
from plugins.llm_anthropic.anthropic_answer import AnthropicAnswer
from plugins.llm_anthropic.anthropic_client import AnthropicAsyncClient
from plugins.llm_anthropic.anthropic_payload import input_schema
from plugins.llm_common.tests.llm_upstream import Upstream, status


#: A picture of one pixel.
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"


def _client(**fields) -> AnthropicAsyncClient:
    return AnthropicAsyncClient(**{"model": "m", "api_key": "k", **fields})


def _body(*messages: ChatMessage, tools=(), **fields) -> dict:
    return _client(**{"enable_prompt_caching": False, **fields}).request_body(list(messages), list(tools))


def _user(text) -> ChatMessage:
    return ChatMessage(role="user", content=text)


def _system(text) -> ChatMessage:
    return ChatMessage(role="system", content=text)


def _calls(*names: str, arguments: str = "{}") -> list[dict]:
    return [{"id": name, "type": "function", "function": {"name": "f", "arguments": arguments}} for name in names]


def _result(call: str, text: str = "r", **fields) -> ChatMessage:
    return ChatMessage(role="tool", tool_call_id=call, content=text, **fields)


def _tool(name: str, parameters=None) -> dict:
    return {"type": "function", "function": {"name": name, "description": "d", "parameters": parameters or {}}}


class TestTheConversation:
    def test_the_system_texts_stand_apart_from_the_turns(self):
        body = _body(_system("You help."), _system("Be brief."), _user("hi"))
        assert body == {"model": "m", "max_tokens": 8192, "system": [{"type": "text", "text": "You help.\nBe brief."}],
                        "messages": [{"role": "user", "content": "hi"}]}

    def test_a_round_of_calls(self):
        turns = _body(_user("q"), ChatMessage(role="assistant", content="ok", tool_calls=_calls("A", arguments='{"a": 1}')),
                      _result("A", "[1, 2]"))["messages"]
        assert turns[1:] == [
            {"role": "assistant", "content": [{"type": "text", "text": "ok"},
                                              {"type": "tool_use", "id": "A", "name": "f", "input": {"a": 1}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "A", "content": "[1, 2]"}]}]

    @pytest.mark.parametrize("arguments,sent", [
        ('{"a": 1}', {"a": 1}), ('{"a": "cut', {}), ("[1]", {}), ("", {}), (None, {}), ({"a": 1}, {"a": 1})])
    def test_the_input_of_an_earlier_call_goes_back_as_an_object(self, arguments, sent):
        """Anything else is refused, in every later request of the session."""
        [_, turn] = _body(_user("q"), ChatMessage(role="assistant", content="", tool_calls=_calls(
            "A", arguments=arguments)))["messages"]
        assert turn["content"][0]["input"] == sent

    @pytest.mark.parametrize("nothing", ["", " \n", [{"type": "text", "text": " "}]])
    @pytest.mark.parametrize("role", ["user", "assistant"])
    def test_a_turn_that_says_nothing_is_left_out(self, role, nothing):
        """The API refuses an empty text."""
        assert _body(ChatMessage(role=role, content=nothing), _user("hi"))["messages"] == [{"role": "user", "content": "hi"}]

    def test_the_parts_of_a_message_become_blocks(self):
        """An empty text is refused."""
        message = _user([{"type": "text", "text": ""}, {"type": "text_file", "name": "n.txt", "content": "port 1"},
                         {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}])
        assert not any(isinstance(part, dict) for part in message.content), "fixture: a message holds its parts as models"
        assert _body(message)["messages"][0]["content"] == [
            {"type": "text", "text": "[File: n.txt]\nport 1"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}}]

    def test_the_marker_between_the_blocks_of_a_task_stays_home(self):
        """Nor does a text that holds nothing else go out: it is empty then."""
        turns = _body(_user([{"type": "text", "text": text} for text in (f"a{CACHE_BP_SENTINEL}b", CACHE_BP_SENTINEL)]),
                      ChatMessage(role="assistant", content="", tool_calls=_calls("A")),
                      _result("A", f"c{CACHE_BP_SENTINEL}d"))["messages"]
        assert turns[0]["content"] == [{"type": "text", "text": "ab"}]
        assert turns[2]["content"][0]["content"] == "cd"

    def test_a_result_given_as_parts_names_its_media(self):
        """The parts are models, which the request cannot carry."""
        [_, turn] = _body(_user("q"), _result("A", [{"type": "text", "text": "t"}, {"type": "image", "image_url": "u"}]))["messages"]
        assert turn["content"][0]["content"] == "t\n[image]"

    @pytest.mark.parametrize("sees", [None, True, False])
    def test_the_images_of_a_result_follow_the_whole_run_of_results(self, monkeypatch, sees):
        """A turn has to begin with all its results."""
        asked = []
        monkeypatch.setattr("plugins.llm_anthropic.anthropic_payload.create_anthropic_multimodal_injection", lambda msg, **how: (
            asked.append(how["supports_vision"]), {"role": "user", "content": [{"type": "text", "text": "IMG"}]})[1])
        shot = [MultimodalToolContent(type="image", path="/x.png", mime_type="image/png")]
        capabilities = None if sees is None else ModelCapabilitiesConfig(image_input=sees)
        turns = _body(_user("q"), ChatMessage(role="assistant", content="", tool_calls=_calls("A", "B")),
                      _result("A", multimodal_content=shot), _result("B"), ChatMessage(role="assistant", content="seen"),
                      capabilities=capabilities)["messages"]
        assert [turn["content"][0]["type"] for turn in turns[2:]] == ["tool_result", "tool_result", "text", "text"]
        assert asked == [sees is not False]

    @pytest.mark.parametrize("declared", [None, "system", "user"])
    def test_a_developer_note_goes_as_a_marked_user_turn(self, declared):
        """The route has no role between the two; a declared one it lacks would be refused in every call."""
        capabilities = ModelCapabilitiesConfig(developer_role=declared) if declared else None
        note = ChatMessage(role="developer", content="step 3", injected_by="loop")
        turns = _body(_user("q"), note, ChatMessage(role="assistant", content="a"), _user("q2"),
                      capabilities=capabilities)["messages"]
        assert turns[1]["role"] == "user" and set(turns[1]) == {"role", "content"}
        assert turns[1]["content"].startswith(NOTE_OPEN) and turns[1]["content"].endswith(NOTE_CLOSE)


class TestTheThinking:
    """The blocks of a turn go back complete and as they came: a part of them is refused."""

    SIGNED = {"type": "thinking", "thinking": "", "signature": "S"}  # the text is empty where the API withholds it

    @staticmethod
    def _sent(*messages, **fields) -> list:
        return [[(block["type"], block.get("signature") or block.get("data") or block.get("id")) for block in turn["content"]]
                for turn in _body(*messages, **fields)["messages"] if turn["role"] == "assistant"]

    @pytest.mark.parametrize("answer", [
        [("thinking", "S1"), ("text", None), ("tool_use", "A"), ("thinking", "S2")],
        [("thinking", "S1"), ("tool_use", "A"), ("thinking", "S2"), ("tool_use", "B")],
        [("redacted_thinking", "R"), ("thinking", "S1"), ("text", None)]])
    def test_a_turn_goes_back_in_the_order_the_model_wrote_it(self, answer):
        turn = self._answered(answer)
        assert self._sent(turn) == [answer]
        assert "_after" not in json.dumps(_body(turn)), "a private key went out"

    @staticmethod
    def _answered(blocks, text: str = "ok") -> ChatMessage:
        """The session's message for an answer of these blocks."""
        content = {"thinking": lambda v: {"type": "thinking", "thinking": "", "signature": v},
                   "redacted_thinking": lambda v: {"type": "redacted_thinking", "data": v},
                   "text": lambda v: {"type": "text", "text": text if v is None else v},
                   "tool_use": lambda v: {"type": "tool_use", "id": v, "name": "f", "input": {}}}
        answer = AnthropicAnswer("anthropic", "m")
        answer.take({"content": [content[kind](value) for kind, value in blocks], "stop_reason": "end_turn"})
        saved = ChatMessage(**answer.result()["assistant"]).model_dump_json(exclude_none=True)
        return ChatMessage.model_validate_json(saved)  # a session is read back from its file

    @pytest.mark.parametrize("extra", ["", " \n", "more"])
    def test_a_further_text_moves_no_block(self, extra):
        """The texts are stored as one, and an empty one is not sent."""
        turn = self._answered([("text", extra), ("tool_use", "A"), ("text", extra), ("thinking", "S2"), ("tool_use", "B")])
        sent = [("tool_use", "A"), ("thinking", "S2"), ("tool_use", "B")]
        assert self._sent(turn) == [[("text", None), *sent] if extra.strip() else sent]

    def test_blocks_without_a_signature_stay_home_and_those_of_another_model_go(self):
        turn = ChatMessage(role="assistant", content="a", thinking_model="another", thinking_blocks=[
            {"type": "thinking", "thinking": "t", "signature": ""}, self.SIGNED])
        assert self._sent(turn) == [[("thinking", "S"), ("text", None)]]
        assert turn.thinking_blocks[1] == self.SIGNED

    def test_a_turn_of_thinking_alone_is_left_out(self):
        assert self._sent(ChatMessage(role="assistant", content="", thinking_blocks=[self.SIGNED])) == []

    @pytest.mark.parametrize("mode,kept", [(None, [1, 1]), ("keep_last", [0, 1]), ("strip", [0, 0])])
    def test_the_declared_mode_says_which_turns_replay(self, mode, kept):
        def turn(text):
            return ChatMessage(role="assistant", content=text, thinking_blocks=[dict(self.SIGNED)], thinking_model="m")
        sent = self._sent(_user("q"), turn("a"), _user("q"), turn("b"), reasoning_details_mode=mode)
        assert [sum(kind == "thinking" for kind, _ in blocks) for blocks in sent] == kept
        assert [blocks[-1] for blocks in sent] == [("text", None)] * 2

    @pytest.mark.parametrize("mode", ["keep_all", "keep_last"])
    def test_blocks_behind_an_edited_history_stay_home(self, mode):
        """They are bound to the one before the edit; also in a turn that still waits for its results."""
        def turn(call):
            return ChatMessage(role="assistant", content="t", tool_calls=_calls(call), thinking_model="m",
                               thinking_blocks=[dict(self.SIGNED)])
        history = [_user("q"), turn("A"), _result("A"), _user("edited"), turn("B"), _result("B")]
        assert self._sent(*history, reasoning_details_mode=mode)[-1][0][0] == "thinking", "fixture: nothing is replayed"
        invalidate_reasoning_artifacts(history, start=3)
        first, last = self._sent(*history, reasoning_details_mode=mode)
        assert last == [("text", None), ("tool_use", "B")]
        assert (first[0][0] == "thinking") is (mode == "keep_all")

    def test_the_layout_reads_an_answer_without_content(self):
        assert thinking_layout.capture(None) == []

    @pytest.mark.parametrize("fields,sent", [
        ({}, {"type": "adaptive"}), ({"thinking_request_shape": "adaptive", "thinking_budget": 4096}, {"type": "adaptive"}),
        ({"thinking_request_shape": "budget", "max_tokens": 9000}, {"type": "enabled", "budget_tokens": 8192}),
        ({"thinking_request_shape": "budget", "thinking_budget": 4096}, {"type": "enabled", "budget_tokens": 4096})])
    def test_the_entry_names_the_shape_of_the_request(self, fields, sent):
        assert _body(_user("q"), include_thinking=True, **fields)["thinking"] == sent
        assert "thinking" not in _body(_user("q"), **fields)

    @pytest.mark.parametrize("fields", [{"thinking_request_shape": "enabled"}, {"reasoning_details_mode": "keep_first"}])
    def test_a_declaration_nobody_knows_is_refused_when_built(self, fields):
        with pytest.raises(ValueError, match=next(iter(fields))):
            _client(**fields)


class TestTheTools:
    def test_a_function_becomes_a_tool_with_an_object_schema(self):
        assert _body(_user("q"), tools=[_tool("a"), {"type": "web_search"}])["tools"] == [
            {"name": "a", "description": "d", "input_schema": {"type": "object", "properties": {}}}]
        assert "tools" not in _body(_user("q"))

    def test_the_keywords_of_a_schema_stay_and_its_noise_goes(self):
        schema = {
            "$schema": "s", "type": "object", "required": ["a"], "additionalProperties": False,
            "properties": {"a": {"type": ["string", "null"], "pattern": "x", "examples": ["y"], "default": None},
                           "examples": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
                           "map": {"type": "object", "additionalProperties": {"$ref": "#/$defs/T"}},
                           "one": {"anyOf": [{"type": "integer", "minimum": 1, "$id": "i"}, {"const": 2}]}},
            "$defs": {"T": {"type": "string", "enum": ["u"], "examples": ["u"]}}}
        assert input_schema(schema) == {
            "type": "object", "required": ["a"],
            "properties": {"a": {"type": ["string", "null"], "pattern": "x", "default": None},
                           "examples": {"type": "array", "items": {"type": "object"}},
                           "map": {"type": "object", "additionalProperties": {"$ref": "#/$defs/T"}},
                           "one": {"anyOf": [{"type": "integer", "minimum": 1}, {"const": 2}]}},
            "$defs": {"T": {"type": "string", "enum": ["u"]}}}


class TestTheCacheMarkers:
    MARK = {"type": "ephemeral"}
    TALK = (_system("s"), _user("q1"), ChatMessage(role="assistant", content="a1"), _user("q2"))

    @staticmethod
    def _marks(body: dict) -> list:
        """Each marker, as the API meets them."""
        tail = [block for turn in body["messages"] if isinstance(turn["content"], list) for block in turn["content"]]
        return [block["cache_control"] for block in [*body.get("tools", ()), *body["system"], *tail] if "cache_control" in block]

    @pytest.mark.parametrize("mode,single,talk", [
        ("multi_turn", True, True), ("auto", False, True), (None, False, True), ("task_sequence", False, False),
        ("off", False, False)])
    def test_the_mode_says_whether_the_conversation_is_marked(self, mode, single, talk):
        for messages, marked in ((self.TALK[:2], single), (self.TALK, talk)):
            body = _body(*messages, enable_prompt_caching=True, prompt_cache_mode=mode)
            assert self._marks(body) == [self.MARK] * (1 + marked)
            assert body["system"][0]["cache_control"] == self.MARK
            assert isinstance(body["messages"][-1]["content"], list) is marked

    def test_a_turn_that_ends_on_results_is_marked_there(self):
        body = _body(_user("q"), ChatMessage(role="assistant", content="", tool_calls=_calls("A")), _result("A"),
                     enable_prompt_caching=True)
        assert body["messages"][-1]["content"][-1]["cache_control"] == self.MARK

    @pytest.mark.parametrize("ttl,mark", [("long", {"type": "ephemeral", "ttl": "1h"}), ("short", MARK), (None, MARK)])
    def test_every_marker_has_the_ttl_and_only_the_last_tool_one(self, ttl, mark):
        """A marker of five minutes in front of one for an hour is refused."""
        client = _client(prompt_cache_ttl=ttl, prompt_cache_mode="multi_turn")
        body = client.request_body(list(self.TALK), [_tool("a"), _tool("b")])
        assert self._marks(body) == [mark] * 3 and "cache_control" not in body["tools"][0]
        assert client.sends_anthropic_markers is True

    def test_switched_off_there_are_none(self):
        client = _client(enable_prompt_caching=False, prompt_cache_mode="multi_turn")
        assert self._marks(client.request_body(list(self.TALK), [_tool("a")])) == []
        assert client.sends_anthropic_markers is False


class TestTheAnswersFormat:
    FORMAT = ResponseFormat(schema={"type": "object", "additionalProperties": False})

    def test_a_schema_goes_beside_the_effort(self):
        client = _client(thinking_level="high")
        assert client.request_body([_user("q")], [], self.FORMAT)["output_config"] == {
            "effort": "high", "format": {"type": "json_schema", "schema": self.FORMAT.schema}}
        assert "output_config" not in _body(_user("q"))

    @pytest.mark.parametrize("wanted,capabilities,why", [
        (ResponseFormat(type=JSON_OBJECT), {"structured_output": True, "json_mode": True}, "no wire field for json_object"),
        (FORMAT, {}, "capabilities.structured_output")])
    async def test_what_the_route_or_the_model_lacks_is_refused_before_the_wire(self, wanted, capabilities, why):
        async with Upstream(status(200)) as upstream:
            client = _client(base_url=upstream.url, capabilities=ModelCapabilitiesConfig(**capabilities))
            with pytest.raises(StructuredOutputUnsupported, match=why):
                await client.chat([_user("q")], response_format=wanted)
            assert upstream.hits == 0


@pytest.mark.parametrize("fields,sent", [
    ({}, {}), ({"thinking_request_shape": "budget", "temperature": 0.2, "top_p": None, "stop_sequences": ["x"]},
               {"temperature": 0.2, "stop_sequences": ["x"]}),
    ({"temperature": 0.2, "stop_sequences": ["x"]}, {"stop_sequences": ["x"]})])
def test_what_the_entry_sets_goes_but_no_sampling_to_a_model_that_thinks(fields, sent):
    body = _body(_user("q"), **fields)
    assert {name: value for name, value in body.items() if name not in ("model", "max_tokens", "messages")} == sent
