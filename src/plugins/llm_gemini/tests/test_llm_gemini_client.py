"""Messages and tools of the OpenAI format in Gemini's."""
from plugins.llm_gemini.gemini_utils import (
    convert_openai_messages_to_gemini,
    convert_openai_tools_to_gemini,
)
from agent_system.llm.models import ChatMessage


# The CRITICAL instruction is always prepended to system messages to prevent MALFORMED_FUNCTION_CALL
CRITICAL_INSTRUCTION = (
    "CRITICAL: When calling functions, output the function name exactly as defined. "
    "Do NOT prepend 'default_api.' or any other namespace. Always generate valid JSON "
    "for function arguments. Properly escape all special characters in JSON strings "
    "(quotes, backslashes, newlines)."
)


#: A picture of one pixel.
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
WEBP = "UklGRjAAAABXRUJQVlA4ICQAAABwAQCdASoBAAEADMDOJaACdAFAAAD+2iYRho1+LuxHGSQAAAA="


class TestGeminiClientMessageConversion:
    """Test message format conversion from ChatMessage to Gemini format."""

    def test_convert_simple_user_message(self):
        """Test conversion of simple user message."""
        messages = [
            ChatMessage(role="user", content="Hello, how are you?")
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        # CRITICAL instruction always present to prevent MALFORMED_FUNCTION_CALL
        assert system_instruction == CRITICAL_INSTRUCTION
        assert len(contents) == 1
        assert contents[0]["role"] == "user"
        assert contents[0]["parts"] == [{"text": "Hello, how are you?"}]

    def test_convert_system_message(self):
        """Test that system messages are extracted separately."""
        messages = [
            ChatMessage(role="system", content="You are a helpful assistant."),
            ChatMessage(role="user", content="Hello")
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        # CRITICAL instruction prepended to user system message
        assert system_instruction.startswith(CRITICAL_INSTRUCTION)
        assert "You are a helpful assistant." in system_instruction
        assert len(contents) == 1  # Only user message
        assert contents[0]["role"] == "user"
        assert contents[0]["parts"][0]["text"] == "Hello"

    def test_convert_assistant_message(self):
        """Test conversion of assistant message."""
        messages = [
            ChatMessage(role="assistant", content="I'm doing well, thank you!")
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        # CRITICAL instruction always present
        assert system_instruction == CRITICAL_INSTRUCTION
        assert len(contents) == 1
        assert contents[0]["role"] == "model"  # Gemini uses "model" instead of "assistant"
        assert contents[0]["parts"] == [{"text": "I'm doing well, thank you!"}]

    def test_convert_tool_response(self):
        """Test conversion of tool response message.
        
        IMPORTANT: Must use role="tool" (not "function") per current Gemini API.
        The "function" role was deprecated in Gemini 1.5.
        """
        messages = [
            ChatMessage(
                role="tool",
                content='{"temperature": 22, "condition": "sunny"}',
                tool_call_id="call_123",
                name="get_weather"
            )
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        # CRITICAL instruction always present
        assert system_instruction == CRITICAL_INSTRUCTION
        assert len(contents) == 1
        # Must be "tool" per current Gemini API (not "function" which was old convention)
        assert contents[0]["role"] == "tool", "Function responses must use role='tool' not 'function'"
        assert "functionResponse" in contents[0]["parts"][0]
        func_response = contents[0]["parts"][0]["functionResponse"]
        assert func_response["name"] == "get_weather"
        assert func_response["response"]["temperature"] == 22
        assert func_response["response"]["condition"] == "sunny"

    def test_convert_assistant_with_tool_calls(self):
        """Test conversion of assistant message with tool calls."""
        messages = [
            ChatMessage(
                role="assistant",
                content="Let me check the weather for you.",
                tool_calls=[
                    {
                        "id": "call_123",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Berlin", "units": "celsius"}'
                        }
                    }
                ]
            )
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        # CRITICAL instruction always present
        assert system_instruction == CRITICAL_INSTRUCTION
        assert len(contents) == 1
        assert contents[0]["role"] == "model"
        assert len(contents[0]["parts"]) == 2  # Text + function call
        
        # Check text part
        assert contents[0]["parts"][0] == {"text": "Let me check the weather for you."}
        
        # Check function call part
        func_call = contents[0]["parts"][1]["functionCall"]
        assert func_call["name"] == "get_weather"
        assert func_call["args"]["city"] == "Berlin"
        assert func_call["args"]["units"] == "celsius"

    def test_convert_multiple_tool_calls(self):
        """Test conversion of assistant message with multiple tool calls."""
        messages = [
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Berlin"}'
                        }
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "get_time",
                            "arguments": '{}'
                        }
                    }
                ]
            )
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        assert len(contents) == 1
        assert len(contents[0]["parts"]) == 2  # Two function calls
        
        assert contents[0]["parts"][0]["functionCall"]["name"] == "get_weather"
        assert contents[0]["parts"][1]["functionCall"]["name"] == "get_time"

    def test_convert_conversation_flow(self):
        """Test conversion of complete conversation with tools."""
        messages = [
            ChatMessage(role="system", content="You are a weather assistant."),
            ChatMessage(role="user", content="What's the weather in Berlin?"),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[{
                    "id": "call_1",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Berlin"}'
                    }
                }]
            ),
            ChatMessage(
                role="tool",
                content='{"temp": 22}',
                tool_call_id="call_1",
                name="get_weather"
            ),
            ChatMessage(role="assistant", content="The weather in Berlin is 22°C.")
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        # CRITICAL instruction prepended
        assert system_instruction.startswith(CRITICAL_INSTRUCTION)
        assert "You are a weather assistant." in system_instruction
        assert len(contents) == 4  # User, Assistant, Function Response, Assistant
        
        assert contents[0]["role"] == "user"
        assert contents[1]["role"] == "model"
        # Must use "tool" not "function" (old convention)
        assert contents[2]["role"] == "tool"
        assert contents[3]["role"] == "model"

    def test_convert_parallel_tool_calls_merged(self):
        """Test that multiple parallel tool responses are merged into single content block.
        
        When a model makes multiple parallel tool calls, Gemini requires all
        corresponding function_responses to be in a single role="tool" content
        block. If they're separate, Gemini returns 400 INVALID_ARGUMENT with
        "Mismatched function_call/function_response pairs".
        
        This test verifies that consecutive tool messages are merged.
        """
        messages = [
            ChatMessage(role="user", content="Get weather for Berlin and time for Tokyo"),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Berlin"}'
                        }
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "get_time",
                            "arguments": '{"city": "Tokyo"}'
                        }
                    },
                    {
                        "id": "call_3",
                        "type": "function",
                        "function": {
                            "name": "get_currency",
                            "arguments": '{"from": "EUR", "to": "JPY"}'
                        }
                    }
                ]
            ),
            # These separate tool responses should be merged
            ChatMessage(
                role="tool",
                content='{"temp": 22}',
                tool_call_id="call_1",
                name="get_weather"
            ),
            ChatMessage(
                role="tool",
                content='{"time": "15:30"}',
                tool_call_id="call_2",
                name="get_time"
            ),
            ChatMessage(
                role="tool",
                content='{"rate": 162.5}',
                tool_call_id="call_3",
                name="get_currency"
            ),
            ChatMessage(role="assistant", content="Results: Berlin is 22°C, Tokyo time is 15:30, and 1 EUR = 162.5 JPY.")
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        # Should have: User, Assistant with 3 calls, SINGLE merged tool response, Assistant response
        assert len(contents) == 4, f"Expected 4 content blocks, got {len(contents)}: {[c.get('role') for c in contents]}"
        
        # Verify structure
        assert contents[0]["role"] == "user"
        assert contents[1]["role"] == "model"
        assert contents[2]["role"] == "tool"
        assert contents[3]["role"] == "model"
        
        # Verify the assistant message has 3 function calls
        assert len(contents[1]["parts"]) == 3
        assert contents[1]["parts"][0]["functionCall"]["name"] == "get_weather"
        assert contents[1]["parts"][1]["functionCall"]["name"] == "get_time"
        assert contents[1]["parts"][2]["functionCall"]["name"] == "get_currency"
        
        # CRITICAL: Verify all 3 tool responses are merged into ONE content block
        tool_response = contents[2]
        assert len(tool_response["parts"]) == 3, f"Expected 3 merged parts, got {len(tool_response['parts'])}"
        
        # Verify each function response is present
        func_names = [p["functionResponse"]["name"] for p in tool_response["parts"]]
        assert "get_weather" in func_names
        assert "get_time" in func_names
        assert "get_currency" in func_names

    def test_convert_tool_calls_with_thought_signature(self):
        """Test that thought signatures are preserved in tool calls (Gemini 3 Pro requirement)."""
        messages = [
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Berlin"}'
                    },
                    # Store thought_signature in OpenAI-compatible format
                    "extra_content": {
                        "google": {
                            "thought_signature": "abc123_test_signature"
                        }
                    }
                }]
            )
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        assert len(contents) == 1
        assert len(contents[0]["parts"]) == 1
        
        part = contents[0]["parts"][0]
        assert "functionCall" in part
        assert part["functionCall"]["name"] == "get_weather"
        # Verify thoughtSignature is included
        assert "thoughtSignature" in part
        assert part["thoughtSignature"] == "abc123_test_signature"

    def test_convert_tool_calls_with_direct_thought_signature(self):
        """Test that direct thought_signature field is also supported."""
        messages = [
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Berlin"}'
                    },
                    # Direct field (fallback)
                    "thought_signature": "direct_signature_xyz"
                }]
            )
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        part = contents[0]["parts"][0]
        assert "thoughtSignature" in part
        assert part["thoughtSignature"] == "direct_signature_xyz"

    def test_convert_multimodal_message_with_image_dict(self):
        """Test conversion of multimodal message with image (dict format)."""
        messages = [
            ChatMessage(
                role="user",
                content=[
                    {"type": "text", "text": "What's in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/webp;base64,{WEBP}"
                        }
                    }
                ]
            )
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        # CRITICAL instruction always present
        assert system_instruction == CRITICAL_INSTRUCTION
        assert len(contents) == 1
        assert contents[0]["role"] == "user"
        assert len(contents[0]["parts"]) == 2
        
        # Check text part
        assert contents[0]["parts"][0] == {"text": "What's in this image?"}
        
        # Check image part (converted to Gemini inlineData format)
        image_part = contents[0]["parts"][1]
        assert "inlineData" in image_part
        assert image_part["inlineData"]["mimeType"] == "image/webp"
        assert image_part["inlineData"]["data"] == WEBP

    def test_convert_multimodal_message_with_image_pydantic(self):
        """Test conversion of multimodal message with Pydantic ImageContent model."""
        from agent_system.llm.models import TextContent, ImageContent
        
        messages = [
            ChatMessage(
                role="user",
                content=[
                    TextContent(type="text", text="Analyze this chart"),
                    ImageContent(
                        type="image_url",
                        image_url={"url": f"data:image/png;base64,{PNG}"}
                    )
                ]
            )
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        assert len(contents) == 1
        assert len(contents[0]["parts"]) == 2
        
        # Check text part
        assert contents[0]["parts"][0] == {"text": "Analyze this chart"}
        
        # Check image part
        image_part = contents[0]["parts"][1]
        assert "inlineData" in image_part
        assert image_part["inlineData"]["mimeType"] == "image/png"
        assert image_part["inlineData"]["data"] == PNG

    def test_convert_multimodal_message_anthropic_format(self):
        """Test conversion of Anthropic-style image format."""
        messages = [
            ChatMessage(
                role="user",
                content=[
                    {"type": "text", "text": "Describe this"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/webp",
                            "data": WEBP
                        }
                    }
                ]
            )
        ]
        
        system_instruction, contents = convert_openai_messages_to_gemini(messages)
        
        assert len(contents) == 1
        parts = contents[0]["parts"]
        assert len(parts) == 2
        
        # Check image conversion from Anthropic format
        image_part = parts[1]
        assert "inlineData" in image_part
        assert image_part["inlineData"]["mimeType"] == "image/webp"
        assert image_part["inlineData"]["data"] == WEBP

    def test_convert_tool_calls_without_thought_signature(self):
        """A step of an earlier turn without a signature gets no dummy.

        Google's validation is only for the CURRENT turn, not historical function calls.
        Setting bypass tokens on ALL function calls without signatures can cause
        MALFORMED_FUNCTION_CALL errors.
        """
        messages = [
            ChatMessage(role="user", content="weather?"),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Berlin"}'
                    }
                    # No thought_signature
                }]
            ),
            ChatMessage(role="tool", tool_call_id="call_1", name="get_weather", content="sunny"),
            ChatMessage(role="user", content="and tomorrow?"),
        ]

        system_instruction, contents = convert_openai_messages_to_gemini(messages)

        part = contents[1]["parts"][0]
        assert "functionCall" in part, "fixture: not the call"
        # Should NOT have thoughtSignature when not present originally
        assert "thoughtSignature" not in part


class TestGeminiClientToolConversion:
    """Test tool schema conversion from OpenAI to Gemini format."""

    def test_convert_simple_tool(self):
        """Test conversion of simple tool schema."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"}
                        },
                        "required": ["city"]
                    }
                }
            }
        ]
        
        function_declarations = convert_openai_tools_to_gemini(tools)
        
        assert len(function_declarations) == 1
        assert function_declarations[0]["name"] == "get_weather"
        assert function_declarations[0]["description"] == "Get current weather for a city"
        assert "parameters" in function_declarations[0]
        assert function_declarations[0]["parameters"]["properties"]["city"]["type"] == "string"

    def test_convert_multiple_tools(self):
        """Test conversion of multiple tools."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {}}
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_time",
                    "description": "Get current time",
                    "parameters": {"type": "object", "properties": {}}
                }
            }
        ]
        
        function_declarations = convert_openai_tools_to_gemini(tools)
        
        assert len(function_declarations) == 2
        assert function_declarations[0]["name"] == "get_weather"
        assert function_declarations[1]["name"] == "get_time"

    def test_convert_tool_without_parameters(self):
        """Test conversion of tool without parameters."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "hello_world",
                    "description": "Say hello"
                }
            }
        ]
        
        function_declarations = convert_openai_tools_to_gemini(tools)
        
        assert len(function_declarations) == 1
        assert function_declarations[0]["name"] == "hello_world"
        assert "parameters" not in function_declarations[0]

    def test_skip_non_function_tools(self):
        """Test that non-function tools are skipped."""
        tools = [
            {
                "type": "function",
                "function": {"name": "test", "description": "Test"}
            },
            {
                "type": "other",  # Invalid type
                "function": {"name": "skip_me"}
            }
        ]
        
        function_declarations = convert_openai_tools_to_gemini(tools)
        
        assert len(function_declarations) == 1
        assert function_declarations[0]["name"] == "test"

    def test_clean_schema_removes_additional_properties(self):
        """Test that additionalProperties and other unsupported fields are removed."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "test_tool",
                    "description": "Test tool with additionalProperties",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "nested": {
                                "type": "object",
                                "properties": {
                                    "value": {"type": "number"}
                                },
                                "additionalProperties": False
                            }
                        },
                        "required": ["name"],
                        "additionalProperties": False,
                        "$schema": "http://json-schema.org/draft-07/schema#"
                    }
                }
            }
        ]
        
        function_declarations = convert_openai_tools_to_gemini(tools)
        
        assert len(function_declarations) == 1
        params = function_declarations[0]["parameters"]
        
        # Check that additionalProperties is removed at root level
        assert "additionalProperties" not in params
        assert "$schema" not in params
        
        # Check that additionalProperties is removed from nested objects
        assert "additionalProperties" not in params["properties"]["nested"]
        
        # Check that valid fields are kept
        assert params["type"] == "object"
        assert "name" in params["properties"]
        assert params["required"] == ["name"]
