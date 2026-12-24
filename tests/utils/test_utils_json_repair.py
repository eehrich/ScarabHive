"""Tests for JSON repair utility in agent_system.utils.json_utils."""

import json
import time

import pytest

from agent_system.utils.json_utils import repair_json


class TestRepairJsonValidInput:
    """Test that valid JSON passes through unchanged."""

    def test_valid_object(self):
        result = repair_json('{"key": "value", "num": 42}')
        assert result == {"key": "value", "num": 42}

    def test_valid_array(self):
        result = repair_json('[1, 2, 3]')
        assert result == [1, 2, 3]

    def test_valid_nested(self):
        raw = '{"a": {"b": [1, 2]}, "c": true}'
        result = repair_json(raw)
        assert result == {"a": {"b": [1, 2]}, "c": True}

    def test_valid_string(self):
        result = repair_json('"hello"')
        assert result == "hello"

    def test_valid_number(self):
        result = repair_json("42")
        assert result == 42


class TestRepairJsonEmptyInput:
    """Test edge cases with empty/whitespace input."""

    def test_empty_string(self):
        assert repair_json("") is None

    def test_whitespace_only(self):
        assert repair_json("   \n  ") is None

    def test_none_like_empty(self):
        # repair_json takes str, but guard against edge cases
        assert repair_json("") is None


class TestRepairJsonTrailingCommas:
    """Test repair of trailing commas."""

    def test_trailing_comma_in_object(self):
        result = repair_json('{"a": 1, "b": 2,}')
        assert result == {"a": 1, "b": 2}

    def test_trailing_comma_in_array(self):
        result = repair_json('[1, 2, 3,]')
        assert result == [1, 2, 3]

    def test_nested_trailing_commas(self):
        result = repair_json('{"a": [1, 2,], "b": {"c": 3,},}')
        assert result == {"a": [1, 2], "b": {"c": 3}}


class TestRepairJsonMissingBrackets:
    """Test repair of truncated JSON with missing closing brackets."""

    def test_missing_closing_brace(self):
        result = repair_json('{"key": "value"')
        assert result is not None
        assert result["key"] == "value"

    def test_missing_closing_bracket(self):
        result = repair_json('[1, 2, 3')
        assert result is not None
        assert result == [1, 2, 3]

    def test_missing_multiple_closings(self):
        result = repair_json('{"a": {"b": [1, 2')
        assert result is not None
        assert result["a"]["b"] == [1, 2]


class TestRepairJsonQuotes:
    """Test repair of quote-related issues."""

    def test_single_quotes(self):
        result = repair_json("{'key': 'value'}")
        assert result == {"key": "value"}

    def test_unquoted_keys(self):
        result = repair_json('{key: "value"}')
        assert result == {"key": "value"}


class TestRepairJsonNonLatinCharacters:
    """Test that non-Latin characters (German, Chinese, etc.) are preserved."""

    def test_german_umlauts(self):
        raw = '{"name": "Müller", "beschreibung": "Größe und Stärke"}'
        result = repair_json(raw)
        assert result["name"] == "Müller"
        assert "Größe" in result["beschreibung"]

    def test_german_text_in_broken_json(self):
        """Test the actual use-case from the bug report: German text with broken structure."""
        raw = '{"name": "Elena", "traits": ["provokant", "intelligent",]}'
        result = repair_json(raw)
        assert result is not None
        assert result["name"] == "Elena"
        assert "provokant" in result["traits"]

    def test_chinese_characters(self):
        result = repair_json("{'key': '统一码'}")
        assert result == {"key": "统一码"}


class TestRepairJsonLLMPatterns:
    """Test common LLM-specific JSON errors."""

    def test_boolean_case_variations(self):
        """LLMs sometimes output Python-style True/False/None."""
        result = repair_json('{"a": True, "b": False, "c": null}')
        assert result == {"a": True, "b": False, "c": None}

    def test_python_none_as_string(self):
        """Python's None is not valid JSON — repair treats it as string 'None'."""
        result = repair_json('{"c": None}')
        # json-repair interprets Python's None as the string "None"
        # since null is the JSON equivalent — this is expected behavior
        assert result is not None
        assert "c" in result

    def test_comments_in_json(self):
        """LLMs sometimes add comments to JSON."""
        raw = '''{
            "key": "value", // this is a comment
            "num": 42
        }'''
        result = repair_json(raw)
        assert result is not None
        assert result["key"] == "value"
        assert result["num"] == 42

    def test_deeply_nested_with_truncation(self):
        """Simulate truncated complex nested JSON (like the character data in the bug)."""
        raw = '{"personality": {"role": "protagonist", "traits": ["brave", "smart"], "goals": ["win"'
        result = repair_json(raw)
        assert result is not None
        assert result["personality"]["role"] == "protagonist"

    def test_large_complex_object(self):
        """Test with a moderately complex object similar to the bug report."""
        raw = json.dumps({
            "operation": "update",
            "character_id": 88,
            "name": "Elena",
            "personality": {
                "role": "protagonist",
                "traits": ["brave", "smart", "stubborn"],
                "background": "A complex backstory with Umlaute: ü, ö, ä",
            },
            "voice_profile": {
                "style": "Modern, scharfzüngig",
                "typical_phrases": ["Phrase one", "Phrase two"],
            },
        }, ensure_ascii=False)
        result = repair_json(raw)
        assert result is not None
        assert result["name"] == "Elena"
        assert result["personality"]["role"] == "protagonist"
        assert "ü" in result["personality"]["background"]


class TestRepairJsonReturnString:
    """Test return_objects=False mode."""

    def test_returns_valid_json_string(self):
        result = repair_json('{"a": 1,}', return_objects=False)
        assert isinstance(result, str)
        parsed = json.loads(result)
        assert parsed == {"a": 1}

    def test_broken_returns_repaired_string(self):
        result = repair_json("{'key': 'value'}", return_objects=False)
        assert isinstance(result, str)
        parsed = json.loads(result)
        assert parsed == {"key": "value"}


class TestRepairJsonColonValuePattern:
    """Test the specific colon-value pattern from the bug report.

    LLM generated: "quirks":":" instead of "quirks":[...]
    """

    def test_value_colon_as_string(self):
        """When LLM writes a colon as value, it should be treated as a string."""
        raw = '{"quirks": ":", "name": "test"}'
        result = repair_json(raw)
        assert result is not None
        assert result["name"] == "test"


# ---------------------------------------------------------------------------
# strip_markdown_fences — consolidation of 3 historical implementations
# (several ad-hoc JSON extraction helpers merged into one, 2026-06-06).
# ---------------------------------------------------------------------------

from agent_system.utils.json_utils import strip_markdown_fences


class TestStripMarkdownFences:
    """Wraps three legacy patterns:

    1. Line-based: split-by-newline, drop first + last
    2. Regex with optional ``json``-language tag
    3. Embedded fence in surrounding prose
    """

    def test_fully_wrapped_with_json_tag(self):
        text = "```json\n{\"a\": 1}\n```"
        assert strip_markdown_fences(text) == '{"a": 1}'

    def test_fully_wrapped_without_language_tag(self):
        text = "```\n{\"b\": 2}\n```"
        assert strip_markdown_fences(text) == '{"b": 2}'

    def test_no_fences_passes_through(self):
        text = '{"c": 3}'
        assert strip_markdown_fences(text) == '{"c": 3}'

    def test_empty_string(self):
        assert strip_markdown_fences("") == ""

    def test_whitespace_only(self):
        assert strip_markdown_fences("   \n  ") == ""

    def test_none_input_safe(self):
        # Defensive — doesn't crash, returns empty
        assert strip_markdown_fences(None) == ""  # type: ignore[arg-type]

    def test_fence_embedded_in_prose(self):
        """LLM output: 'Here is the answer: ```json\n{...}\n``` And done.'"""
        text = (
            "Here is the answer:\n"
            "```json\n"
            "{\"d\": 4}\n"
            "```\n"
            "And done."
        )
        assert strip_markdown_fences(text) == '{"d": 4}'

    def test_surrounding_whitespace(self):
        text = "   ```json\n{\"e\": 5}\n```   "
        assert strip_markdown_fences(text) == '{"e": 5}'

    def test_multiline_content_preserved(self):
        text = "```json\n{\n  \"f\": [\n    1, 2, 3\n  ]\n}\n```"
        result = strip_markdown_fences(text)
        # Inner newlines preserved
        assert result.startswith("{")
        assert result.endswith("}")
        assert "\"f\"" in result
        assert "[\n" in result

    def test_python_language_tag_works(self):
        """Non-JSON language tag — strip still works (we don't care about
        the language)."""
        text = "```python\nprint(1)\n```"
        assert strip_markdown_fences(text) == "print(1)"

    def test_no_trailing_fence_treated_as_starting_fence_only(self):
        """Missing closing fence — defensive: strip what's after the open."""
        text = "```json\n{\"x\": 1}"
        result = strip_markdown_fences(text)
        # Best-effort: returns content after opening fence
        assert '"x"' in result

    def test_inline_fence_short(self):
        """Inline ``` `` short form (no newline) — falls through to regex."""
        # Mirror existing behavior: single-line fence
        text = "Here: ```{\"a\": 1}```"
        result = strip_markdown_fences(text)
        # Should extract inner content or return stripped
        assert "1" in result

    FENCED_IN_A_STRING = json.dumps({"summary": "Run ```bash\npytest -q\n``` first", "score": 7})
    RAW_LINE_BREAKS = '{"summary": "Run\n```bash\npytest -q\n```\nfirst", "score": 7}'

    @pytest.mark.parametrize("answer", [
        FENCED_IN_A_STRING, f"[{FENCED_IN_A_STRING}]", RAW_LINE_BREAKS, FENCED_IN_A_STRING.replace("7}", "7,}")],
        ids=["object", "list", "raw line breaks", "broken"])
    @pytest.mark.parametrize("wrapper", ["{}", "```json\n{}\n```", "```json\n{}\n```\nNote: done.", "Here:\n```\n{}\n```\nDone."],
                             ids=["bare", "fenced", "a note behind", "in prose"])
    def test_a_fence_inside_a_string_is_content(self, answer, wrapper):
        """Cut there, a valid answer is lost, or a document is stored as the inside of one of its strings."""
        assert strip_markdown_fences(wrapper.replace("{}", answer)) == answer

    @pytest.mark.parametrize("text, inner", [
        ('Here: {"note": "```x```"}', 'Here: {"note": "```x```"}'),
        ('{"a": 1}\n```json\n{"b": 2}\n```', '{"b": 2}'),
        ('[Note] see {x}:\n```json\n{"b": 2}\n```', '{"b": 2}'),
        ('[1] says:\n```json\n{"b": 2}\n```', '{"b": 2}'),
        ('```json\n{"a": 1}\n```\nor\n```json\n{"b": 2}\n```', '{"a": 1}'),
        ('```\n{"a": 1}\n{"b": 2}\n```', '{"a": 1}\n{"b": 2}'),
        ('```json {"a": 1}```', '{"a": 1}'),
        ("Do:\n```py\nx = 1```\nmore\n```js\ny\n```", "x = 1"),
        ("```md\n# T\n```\ncode\n```\nend\n```", "# T\n```\ncode\n```\nend"),
        ("```true```", "true"),
        ("a ``` b", "a ``` b"),
        ('{"a": 1}\nExample:\n```python\nx = {}\n```', '{"a": 1}'),
        ('["a", "b"]\n\nNote: run ```ls```', '["a", "b"]'),
        ('{} was empty, corrected:\n```json\n{"a": 1}\n```', '{"a": 1}'),
        ('{} is empty, see:\n```bash\nls\n```', "ls"),
        ('["quoted" remark] follows:\n```json\n{"a": 1}\n```', '{"a": 1}'),
        ('{"a": 1,}\nrun:\n```bash\nls\n```', '{"a": 1,}\nrun:\n```bash\nls\n```'),
        ('{"a": ...} is the shape:\n```json\n{"a": 1,}\n```', '{"a": 1,}'),
        ('{"a": "```json\\n",\n[]', '{"a": "```json\\n",\n[]'),
        ("```json\n```", "```json\n```"),
        ('I ran ```pytest -q``` first.\n```json\n{"a": 1}\n```', '{"a": 1}'),
        ("I ran ```pytest``` first.\nDo:\n```bash\nls\n```", "ls"),
        ('I ran ```pytest```:\n```json {"a": 1, b: 2} ```', '{"a": 1, b: 2}'),
        ('```bash\nls\n```\nResult:\n```json\n{"a": 1}\n```', '{"a": 1}'),
        ('Ran:\n```bash\nls\n```\n```json\n{"a": 1,}\n```\n```json\n{"b": 2}\n```', '{"a": 1,}'),
        ("```bash\nls\n```\nand\n```\nplain\n```", "ls\n```\nand\n```\nplain"),
        ('See ["a"]:\n```bash\nls\n```', "ls"),
        ('Set ```[a]``` in\n```ini\n[a]\nb=1\n```\nthen:\n```json\n{"a": 1}\n```', '{"a": 1}'),
        ("```ini\n[a]\nb=1\n```", "[a]\nb=1"),
        ('```{.json}\n{"a": 1}\n```', '{"a": 1}'),
        ('````json\n{"a": 1}\n````', '{"a": 1}'),
        ("````\nplain\n````", "plain"),
        ("```bash\nls\n```\n```json\n[1, 2]\n```", "[1, 2]"),
        ('```ls``` ran.\n```json\n{"a": 1}\n```', '{"a": 1}'),
        ('Do ```\nls ``` for ```json {"a": 1} ``` now', '{"a": 1}'),
    ])
    def test_which_fence_counts(self, text, inner):
        assert strip_markdown_fences(text) == inner

    @pytest.mark.parametrize("text", [
        'I ran ```pytest``` first.\n{"a": 1}', '```bash\nls\n```\n{"a": ["x"]}', 'Result: {"a": 1}\n```bash\nls\n```',
        "```ls``` ran.", '["a"] was wrong. {"b": 1}', 'I ran ```ls```:\n["use ```{}``` here"]\n{"a": 1}',
        '{"a": 1}\n{"b": "```x```"}', '```bash\nls\n```\n{"a": 1, "b": [1, 2}', '[{"a": "```x```"} is] cut:\n```bash\nls\n```'])
    def test_json_outside_of_every_block_stays_readable(self, text):
        """Cut down to the block, or to the word in the fence, the answer would be gone."""
        assert strip_markdown_fences(text) == text

    @pytest.mark.parametrize("text", [
        '["a" x ' * 40_000 + "```", "```\nabc " + "`" * 12_000 + "x", "a ```b c d\n" * 8_000],
        ids=["broken lists", "a run of backticks", "fences that nothing closes"])
    def test_a_long_answer_is_read_at_once(self, text):
        """It is read on the event loop."""
        start = time.perf_counter()
        strip_markdown_fences(text)
        assert time.perf_counter() - start < 2

    def test_brackets_nested_deeper_than_python_counts_are_text(self):
        text = "[" * 100_000 + "```"
        assert strip_markdown_fences(text) == text

    def test_the_times_of_a_log_are_no_lists(self):
        log = "[12:30:01] one more file\n" * 600
        assert strip_markdown_fences(log + "```\nls\n```\n```json\n{\"a\": 1}\n```") == '{"a": 1}'

    @pytest.mark.parametrize("broken, behind", [
        (r'{"code": "```py\nx\n```", "b": [1, 2', ""), (r'{"code": "```py\nx', ""), ('{"a": 1,}', "``` ok."),
        ('{"a": "5" tall"}', "``` ok."), ('{"a": "5" tall"}', "\n```\nNote: ok."), (r'{"a": "\"```\"", "b": 1,}', "``` ok.")],
        ids=["cut off", "cut off in a string", "closed inline", "a quote too many", "... on several lines", "escaped quotes"])
    def test_a_fence_inside_a_string_of_broken_json_closes_nothing(self, broken, behind):
        """What is cut there is lost for the repair as well."""
        assert strip_markdown_fences(f"```json\n{broken}{behind}") == broken

    def test_idempotent(self):
        """Apply twice → same result. Important for defensive pipelines
        that might call it multiple times."""
        text = "```json\n{\"a\": 1}\n```"
        once = strip_markdown_fences(text)
        twice = strip_markdown_fences(once)
        assert once == twice

    def test_parses_as_valid_json_after_strip(self):
        """Integration: result of strip is parseable as JSON."""
        text = "```json\n{\"a\": [1, 2, 3], \"b\": \"hello\"}\n```"
        stripped = strip_markdown_fences(text)
        parsed = json.loads(stripped)
        assert parsed == {"a": [1, 2, 3], "b": "hello"}
