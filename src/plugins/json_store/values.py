"""JSON values: parsing the model's text, paths into a document, merging, types and key models, sizes and outlines."""

from __future__ import annotations

import json
import logging
import re
from difflib import get_close_matches
from typing import Any, Dict, List, Optional, Tuple

from agent_system.utils.json_utils import repair_json, strip_markdown_fences
from agent_system.utils.suggest import suggest_path

from .base import JsonStoreBase

logger = logging.getLogger(__name__)


class JsonValues(JsonStoreBase):
    """JSON values: parsing the model's text, paths into a document, merging, types and key models, sizes and outlines."""

    @staticmethod
    def _parse_json_text(text: str) -> Tuple[Any, List[str]]:
        """Parse ``json_text`` tolerantly. Returns (value, applied_repairs).

        Strict parse first; on failure the shared repair_json (json-repair
        lib) recovers common LLM mistakes (raw newlines in strings, missing
        commas, truncation). Raises ``ValueError`` with an agent-actionable
        message when even repair can't produce an object/array.
        """
        repairs: List[str] = []
        candidate = strip_markdown_fences(text)
        if candidate != text.strip():
            repairs.append("stripped_code_fence")
        try:
            return json.loads(candidate), repairs
        except json.JSONDecodeError as first_err:
            repaired = repair_json(candidate)
            # Only accept containers from the repair path: for document input a
            # scalar result means the repairer swallowed non-JSON prose.
            if isinstance(repaired, (dict, list)):
                repairs.append("auto_repaired_json")
                return repaired, repairs
            raise ValueError(
                f"Invalid JSON at line {first_err.lineno} column {first_err.colno}: "
                f"{first_err.msg}. Auto-repair could not recover a JSON "
                f"object/array — check for truncation or non-JSON content, then resend."
            ) from first_err

    def _extract_payload(self, params: Dict[str, Any]) -> Tuple[Any, List[str]]:
        """Get the input value from ``data`` (preferred) or ``json_text``."""
        if "data" in params and params["data"] is not None:
            return params["data"], []
        json_text = params.get("json_text")
        if isinstance(json_text, str) and json_text.strip():
            return self._parse_json_text(json_text)
        raise ValueError("Provide the JSON either as 'data' (object) or 'json_text' (string).")

    @staticmethod
    def _as_index(seg: Any) -> Optional[int]:
        """Non-negative list index from a path segment, else None."""
        if isinstance(seg, int):
            return seg
        s = str(seg)
        return int(s) if s.isdigit() else None

    #: One path segment and its dot: a name, bare or quoted, then its [n] indices. Models quote a key that holds
    #: a space (people."Ada Lovelace".age); inside the quotes a dot or a bracket belongs to the key.
    _SEGMENT = re.compile(
        r"""\s*(?:"([^"]+)"|'([^']+)'|`([^`]+)`|([^.\[\]]*))((?:\[\d+\])*)\s*(?:\.|\Z)""")

    @classmethod
    def _split_path(cls, path: str) -> List[Any]:
        """``a.b[2].c`` -> ['a', 'b', 2, 'c']; ``[0].x`` -> [0, 'x']; ``a."b.c"`` -> ['a', 'b.c']."""
        segments: List[Any] = []
        pos = 0
        while pos < len(path):
            m = cls._SEGMENT.match(path, pos)
            if not m:
                raise ValueError(f"Invalid path segment: '{path[pos:].split('.')[0].strip()}'")
            pos = m.end()
            quoted, indices = m.group(1) or m.group(2) or m.group(3), m.group(5)
            name = quoted or m.group(4).strip()
            if name:
                segments.append(name)
            for idx in re.findall(r"\[(\d+)\]", indices):
                segments.append(int(idx))
        if not segments:
            raise ValueError("Empty path")
        return segments

    @classmethod
    def _resolve(cls, value: Any, segments: List[Any]) -> Any:
        """Walk ``segments`` down ``value`` with agent-friendly errors."""
        current = value
        for seg in segments:
            if isinstance(current, list):
                idx = cls._as_index(seg)
                if idx is None or not (0 <= idx < len(current)):
                    raise ValueError(f"Path segment '{seg}' not found (list of length "
                                     f"{len(current)})")
                current = current[idx]
            elif isinstance(current, dict):
                if seg not in current:
                    hint = suggest_path(str(seg), [str(k) for k in current])
                    raise ValueError(
                        f"Path segment '{seg}' not found"
                        + (f" — did you mean '{hint}'?" if hint else "")
                        + f" (available keys: {list(current.keys())[:15]})")
                current = current[seg]
            else:
                raise ValueError(f"Cannot descend into {type(current).__name__} at '{seg}'")
        return current

    @classmethod
    def _deep_merge(cls, base: Any, incoming: Any, array_mode: str) -> Any:
        """Non-mutating deep merge: dicts merge recursively, arrays replace
        (or concat), scalars overwrite. ``base`` is never modified, so a
        failed post-merge check needs no rollback."""
        if isinstance(base, dict) and isinstance(incoming, dict):
            result = dict(base)
            for key, value in incoming.items():
                result[key] = (cls._deep_merge(base[key], value, array_mode)
                               if key in base else value)
            return result
        if isinstance(base, list) and isinstance(incoming, list) and array_mode == "concat":
            return base + incoming
        return incoming

    @staticmethod
    def _json_type_name(value: Any) -> str:
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, str):
            return "string"
        if isinstance(value, int):
            return "integer"
        if isinstance(value, float):
            return "number"
        if isinstance(value, list):
            return "array"
        if isinstance(value, dict):
            return "object"
        return "null" if value is None else type(value).__name__

    def _check_type(self, value: Any, type_name: str, path: str,
                    violations: List[str]) -> None:
        """Enforce a leaf type constraint. ``None`` always passes (a typed field
        left empty/optional must not block the write — the bug class this guards
        against is the wrong CONTAINER, e.g. an array where a scalar belongs, not
        a null). An unrecognised type name is treated as free (a config typo must
        not punish the agent)."""
        check = self._JSON_TYPE_CHECKS.get(type_name.strip().lower())
        if check is None or value is None or check(value):
            return
        violations.append(
            f"'{path}' must be {type_name.strip().lower()} but is "
            f"{self._json_type_name(value)}")

    def _resolve_key(self, key: str, allowed: List[str]) -> Optional[str]:
        """Map an unknown key to an allowed one: explicit alias first, then a
        confident fuzzy match (typos like 'genere'→'genre'). None if neither.
        Semantic renames (e.g. synopsis→synopsis_text) that fuzzy is too weak
        for belong in the ``key_aliases`` config."""
        alias = self._key_aliases.get(key)
        if alias and alias in allowed:
            return alias
        close = get_close_matches(key, allowed, n=1, cutoff=0.85)
        return close[0] if close else None

    def _normalize_keys(self, value: Any, model: Any, path: str,
                        remaps: List[str], violations: List[str]) -> Any:
        """Return a copy of ``value`` with unknown keys remapped to the closest
        allowed key (recording each remap); keys that can't be mapped are left
        in place and recorded as violations (with a 'did you mean' hint).

        Model semantics: dict = allowed keys at this level ("*" = any key,
        models the children); empty dict = free subtree; a string node = a leaf
        TYPE constraint (e.g. "string", "array"); a one-element LIST node
        (``[elem_model]``) asserts the value is an array and models each element;
        other scalars are free."""
        if isinstance(model, str):
            # Leaf type constraint — the value carries no keys to model further.
            self._check_type(value, model, path, violations)
            return value
        if isinstance(model, list):
            # Array constraint: the value must be a list; each element is modeled
            # by model[0] (or {} = free). Asserts array-ness so a bare object is
            # rejected instead of silently passing as a single element.
            if value is None:
                return value
            if not isinstance(value, list):
                violations.append(f"'{path}' must be array but is "
                                  f"{self._json_type_name(value)}")
                return value
            elem_model = model[0] if model else {}
            return [self._normalize_keys(v, elem_model, f"{path}[{i}]",
                                         remaps, violations)
                    for i, v in enumerate(value)]
        if not isinstance(model, dict) or not model:
            return value
        if isinstance(value, list):
            return [self._normalize_keys(v, model, f"{path}[{i}]", remaps, violations)
                    for i, v in enumerate(value)]
        if not isinstance(value, dict):
            return value
        wildcard = model.get("*")
        allowed = [k for k in model if k != "*"]
        result: Dict[str, Any] = {}
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            if key in model:
                result[key] = self._normalize_keys(child, model[key], child_path,
                                                   remaps, violations)
            elif wildcard is not None:
                result[key] = self._normalize_keys(child, wildcard, child_path,
                                                   remaps, violations)
            else:
                target = self._resolve_key(key, allowed)
                if target and target not in value and target not in result:
                    remaps.append(f"{child_path} → {target}")
                    tgt_path = f"{path}.{target}" if path else target
                    result[target] = self._normalize_keys(child, model[target], tgt_path,
                                                           remaps, violations)
                else:
                    # Not auto-remapped (no confident match, or the target key is
                    # already present). Suggest the nearest allowed key loosely so
                    # the agent knows how to correct it.
                    suggest = target or next(
                        iter(get_close_matches(key, allowed, n=1, cutoff=0.5)), None)
                    hint = (f" (did you mean '{suggest}'?)" if suggest
                            else f" (allowed: {allowed})")
                    violations.append(f"'{child_path}'{hint}")
                    result[key] = child  # keep so the doc is rejected, not silently dropped
        return result

    def _apply_key_model(self, doc_name: str, value: Any) -> Tuple[Any, List[str], List[str]]:
        """(normalized_value, remaps, violations) for ``doc_name``'s key model.
        A ``"*"`` entry is a default model applied to any doc without its own —
        so auto-id documents (a writer's unnamed delta) are validated against the
        same schema at write time, not only when merged into a named target."""
        model = self._key_models.get(doc_name)
        if model is None:
            model = self._key_models.get("*")
        if not model:
            return value, [], []
        remaps: List[str] = []
        violations: List[str] = []
        normalized = self._normalize_keys(value, model, "", remaps, violations)
        return normalized, remaps, violations

    # ------------------------------------------------------------------
    # Result / storage helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _size(value: Any) -> int:
        return len(json.dumps(value, ensure_ascii=False))

    @staticmethod
    def _canonical(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, indent=2)

    @staticmethod
    def _top_level(value: Any) -> Any:
        if isinstance(value, dict):
            keys = list(value.keys())
            return keys[:15] + ([f"+{len(keys) - 15} more"] if len(keys) > 15 else [])
        if isinstance(value, list):
            return f"array[{len(value)}]"
        return type(value).__name__

    def _summary(self, name: str, value: Any, size: int, **extra: Any) -> Dict[str, Any]:
        return {"status": "ok", "doc": name, "chars": size,
                "top_level": self._top_level(value), **extra}

    def _key_model_error(self, violations: List[str]) -> Dict[str, Any]:
        shown = violations[:10]
        more = f" (+{len(violations) - 10} more)" if len(violations) > 10 else ""
        return {
            "status": "error",
            "error": f"Key model violation(s): {'; '.join(shown)}{more}. Rename the "
                     f"flagged key to the suggested/allowed one and use the required "
                     f"type — do not invent fields or change types.",
        }

    @classmethod
    def _outline(cls, value: Any, depth: int) -> Any:
        if isinstance(value, dict):
            if depth <= 0:
                return f"object({len(value)} keys)"
            return {k: cls._outline(v, depth - 1) for k, v in value.items()}
        if isinstance(value, list):
            if not value:
                return "array(empty)"
            if depth <= 0:
                return f"array({len(value)})"
            return [cls._outline(value[0], depth - 1)] + (
                [f"... +{len(value) - 1} more"] if len(value) > 1 else []
            )
        if isinstance(value, str):
            return f"string({len(value)})"
        return type(value).__name__ if value is not None else "null"

    # ------------------------------------------------------------------
    # Tool entrypoint (single tool, dispatched via 'operation' — keeps the
    # agent's tool list small, same pattern as sub_agent_manager)
    # ------------------------------------------------------------------
