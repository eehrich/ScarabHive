import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import json_repair as _json_repair_lib

__all__ = ["dumps_lenient", "safe_serialize", "repair_json", "strip_markdown_fences"]

logger = logging.getLogger(__name__)


#: An opening fence with what stands behind it: an info line ("json", "{.json}"), or a tag right before the JSON.
_FENCE = re.compile(r"`{3,}(?:[^\n`{\[]*(?:\{\.[^\n`}]*\}[ \t]*)?\n|[\w+-]*[ \t]*(?=[{\[\"]))?\s*")
_INLINE_FENCE = re.compile(r"`{3,}[^`\n]+`{3,}")
_CLOSING_FENCE = re.compile(r"^[ \t]*`{3,}|(?<!`)`{3,}[ \t]*$", re.MULTILINE)
#: Inside JSON: a string, or a fence outside of all strings. One without an end on its line is cut off, or begins with a
#: quote too many: then the fence right behind a bracket is outside after all.
_STRING_OR_FENCE = re.compile(r'"(?:[^"\\\n]|\\.)*"|"(?:(?![}\]][ \t]*```)[^"\\\n]|\\.)*|(```)')
#: A bracket that may begin a JSON value with strings in it; most of those in prose ("[see 2]", "{x}", "[12:30]") do not.
_BRACKET = re.compile(r'\{\s*"|\[\s*[\[{"]')
_JSON_BEGINS = re.compile(r"\{\s*[\"'}]|\[\s*[\[{\"']")
_LENIENT_JSON = json.JSONDecoder(strict=False)


def _json_end(text: str, start: int) -> Optional[int]:
    """Where the JSON object or list that begins at *start* ends; None if there is none."""
    if text[start:start + 1] not in ("{", "["):
        return None
    try:
        return _LENIENT_JSON.raw_decode(text, start)[1]
    except (ValueError, RecursionError):
        return None


def _fence_outside_strings(text: str, begin: int) -> int:
    """Where the first fence stands that no string of the JSON from *begin* on holds, or -1."""
    return next((token.start() for token in _STRING_OR_FENCE.finditer(text, begin) if token[1]), -1)


def _holds_json(text: str, fence: "re.Match[str]") -> bool:
    """Whether what stands behind *fence* is JSON, whole or broken."""
    return bool(_JSON_BEGINS.match(text, fence.end()) or _json_end(text, fence.end()))


def _opening_fence(text: str) -> Optional["re.Match[str]"]:
    """The first fence that wraps JSON, else the first of any block -- or None, if the JSON stands outside of the blocks.

    No fence of a string in a JSON value counts, nor the marks of a word in a sentence (```ls```).
    """
    position, fence = 0, _FENCE.search(text)
    block, bare, closing, broken = None, False, True, 0
    while fence or (block and not bare):
        bracket = _BRACKET.search(text, position, fence.start() if fence else len(text))
        if bracket:
            try:
                position = _LENIENT_JSON.raw_decode(text, bracket.start())[1]
            except (ValueError, RecursionError) as exc:
                broken += 1
                if broken > 500 or not isinstance(exc, json.JSONDecodeError):  # each one costs a look through the whole text
                    return fence
                position = exc.pos  # up to the error a fence is in a string
            bare = bare or "{" in text[bracket.start():position]
        elif not fence:
            break
        elif _holds_json(text, fence):
            return fence
        elif (word := _INLINE_FENCE.match(text, fence.start())) and word[0] != text:
            position = word.end()
        else:
            block = block or fence
            closing = closing and _CLOSING_FENCE.search(text, fence.end())  # once there is none, there is none further on
            end = closing.start() if closing else text.find("```", fence.end())
            position = end + 3 if end >= 0 else len(text)
        if fence and position > fence.start():
            fence = _FENCE.search(text, position)
    return None if bare else block


def strip_markdown_fences(text: str) -> str:
    """What the Markdown code fence of a model's answer holds; without one the text itself, stripped.

    Of several blocks the first with JSON counts, else the first. JSON beside blocks of something else (a command it
    ran) stands in the text: that comes back whole, and so it does when a fence only marks a word (```ls```).
    A fence inside a JSON string is content, not a wrapper: ``{"note": "run ```ls``` first"}`` comes back unchanged.
    An answer that begins with a JSON object or list and goes on in prose is that value, unless its fence holds JSON too.
    An opening fence at the very start needs no closing one (a cut-off answer).
    """
    text = (text or "").strip()
    fence = _opening_fence(text)
    begin = fence.end() if fence else 0
    end = _json_end(text, begin) if fence else None
    if end is not None and text[end:].lstrip()[:3] in ("", "```"):
        return text[begin:end]
    first = _json_end(text, 0)
    if end is None and first is not None and text[1:first - 1].strip() and _FENCE.search(text, first) and (
            text[first:].lstrip()[:1] not in ("{", "[")):
        return text[:first]
    if fence is None:
        return text
    if fence.start() == 0 and text.endswith("```"):
        end = len(text.rstrip("`"))
    else:
        end = _closing_fence(text, begin)
        if end < 0:
            end = len(text) if fence.start() == 0 else begin
    return text[begin:end].strip() or text


def _closing_fence(text: str, begin: int) -> int:
    """Where the block that begins at *begin* is closed, or -1."""
    if _JSON_BEGINS.match(text, begin):  # broken or cut off: a fence in one of its strings closes nothing
        return _fence_outside_strings(text, begin)
    closing = _CLOSING_FENCE.search(text, begin)
    return closing.start() if closing else text.find("```", begin)


def repair_json(
    raw: str,
    *,
    ensure_ascii: bool = False,
    return_objects: bool = True,
) -> Optional[Any]:
    """Repair malformed JSON strings, typically from LLM output.

    json-repair makes something of almost any text: never use it for what a tool will run on (:func:`parse_tool_arguments`).

    Args:
        raw: The potentially malformed JSON string.
        ensure_ascii: False keeps non-Latin characters as they are.
        return_objects: False returns the repaired JSON string instead of the parsed object.

    Returns None for blank input and for an empty result.
    """
    if not raw or not raw.strip():
        return None

    try:
        result = _json_repair_lib.repair_json(
            raw,
            return_objects=return_objects,
            ensure_ascii=ensure_ascii,
        )
    except Exception:
        logger.debug("json-repair failed for input (length %d)", len(raw), exc_info=True)
        return None

    # json-repair returns "" where it finds no JSON at all
    if result == "" or result is None:
        return None

    if not return_objects:
        try:
            json.loads(result)  # type: ignore[arg-type]
        except (json.JSONDecodeError, TypeError):
            return None

    return result


def safe_serialize(obj: Any) -> str:
    """JSON of any object, never an exception: a value JSON has no type for becomes ``<TypeName>``."""
    def _convert(o):
        if isinstance(o, (str, int, float, bool)) or o is None:
            return o
        if isinstance(o, dict):
            return {str(k): _convert(v) for k, v in o.items()}
        if isinstance(o, (list, tuple, set)):
            return [_convert(v) for v in o]
        return f"<{type(o).__name__}>"

    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        try:
            return json.dumps(_convert(obj), ensure_ascii=False)
        except Exception:
            return json.dumps({"error": f"Unserializable object of type {type(obj).__name__}"}, ensure_ascii=False)


def dumps_lenient(obj: Any, indent: Optional[int] = None) -> str:
    """JSON for showing: non-ASCII kept, and a value JSON has no type for (a datetime, a Path) written as its ``str()``."""
    return json.dumps(obj, indent=indent, ensure_ascii=False, default=str)


def json_problem(value: Any) -> str:
    """Why a request cannot carry *value* as JSON, or "". Python reads and writes more than JSON has."""
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except UnicodeEncodeError:
        return "a string holds half a character (a lone surrogate)"
    except RecursionError:
        return "it is nested too deeply"
    except ValueError:
        return "a number is NaN, infinite or too large"
    except TypeError as exc:
        return str(exc)
    return ""


def parse_tool_arguments(raw: Union[str, Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], str]:
    """Read a model's tool-call arguments, given as text or as an object: the one reading execution and history share.

    Returns ``(arguments, "")``, or ``(None, problem)`` for a call that must not run. Nothing is repaired: a repair makes
    something of any text, and the call would run on a guess. Two readings guess nothing and stay: a control character
    inside a string is taken literally (``strict=False``), and a single object wrapped in a list is unwrapped.
    What no provider can send is refused here as well: in the history it would fail every later request.
    """
    try:
        value = json.loads(raw, strict=False) if isinstance(raw, str) else raw
    except RecursionError:
        return None, "the arguments are nested too deeply"
    except ValueError as exc:  # also a number of more digits than Python converts
        return None, str(exc)
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict):
        value = value[0]
    if not isinstance(value, dict):
        return None, "the arguments are valid JSON but not an object"
    problem = json_problem(value)
    return (None, problem) if problem else (value, "")


def _is_object_text(raw: Any) -> bool:
    """Whether *raw* is a JSON object as text already, without a control character in a string."""
    try:
        return isinstance(raw, str) and isinstance(json.loads(raw), dict)
    except json.JSONDecodeError:
        return False


def history_safe_tool_calls(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The tool calls as the chat history stores them: their arguments always a JSON object.

    Providers that validate the history refuse every later request of a session with one broken call in it.

    Stored is what execution ran on (:func:`parse_tool_arguments`), and ``{}`` for a call it rejected; the paired error
    message tells the model. Never a repaired guess: next to the error it looks like a good call, and the model could send
    it again. Copies only where a fix is needed: execution must see the raw string to reject the call.
    """
    safe: List[Dict[str, Any]] = []
    for tc in tool_calls:
        func = tc.get("function") if isinstance(tc, dict) else None
        raw = func.get("arguments") if isinstance(func, dict) else None
        fixed: Optional[str] = None
        if isinstance(raw, dict) or (isinstance(raw, str) and raw.strip()):
            arguments, problem = parse_tool_arguments(raw)
            if arguments is None:
                fixed = "{}"
                logger.warning("Tool call arguments were rejected (%s, len=%d) -- history stores {}", problem, len(raw))
            elif not _is_object_text(raw):
                fixed = json.dumps(arguments, ensure_ascii=False)
        elif isinstance(func, dict):
            # An Ollama call may carry none; other providers refuse the missing key after a fallback.
            fixed = "{}"
        if fixed is not None:
            safe.append({**tc, "function": {**func, "arguments": fixed}})
        else:
            safe.append(tc)
    return safe
