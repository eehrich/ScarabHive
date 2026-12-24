"""A tool's JSON Schema as Gemini's function declarations take it, natively and through OpenRouter.

Gemini knows seven keywords. What the others say goes into the description, where the model still reads it.

A schema is read into a node, and only the finished node is written out, so that what is merged is never a text.
Beside Gemini's keywords a node has ``words`` for what they do not hold, ``choice`` for the options of each choice,
``kinds``, the types it takes, where that is not its own alone (none: only null), and ``own`` when it asks for more
than its choices do.
"""
from __future__ import annotations

import json
from typing import Any, Iterable, Iterator, Optional
from urllib.parse import unquote

__all__ = ["sanitize_schema_for_gemini"]

_Node = dict[str, Any]

#: The keywords Gemini knows, with what each must be, and the type it is refused beside another of.
_KEPT = {"type": (str, list), "description": str, "enum": list, "properties": dict, "required": list,
         "items": (dict, list, bool), "nullable": bool}
_ONLY_FOR = {"enum": "string", "properties": "object", "required": "object", "items": "array"}
#: Limits, the words the description says them in, and the types they are for.
_NUMBER, _STRING, _ARRAY, _OBJECT = ("integer", "number"), ("string",), ("array",), ("object",)
_LIMITS = {
    "minimum": ("min", _NUMBER), "maximum": ("max", _NUMBER), "exclusiveMinimum": ("exclusive min", _NUMBER),
    "exclusiveMaximum": ("exclusive max", _NUMBER), "multipleOf": ("multiple of", _NUMBER),
    "minLength": ("min length", _STRING), "maxLength": ("max length", _STRING), "pattern": ("pattern", _STRING),
    "minItems": ("min items", _ARRAY), "maxItems": ("max items", _ARRAY),
    "minProperties": ("min properties", _OBJECT), "maxProperties": ("max properties", _OBJECT), "default": ("default", ())}
#: A choice of these alone is one value.
_VALUE = {"const", "type", "title", "description", "default"}
#: How many schemas a parameter, and all of them, may grow to before references are cut: definitions that name each
#: other multiply. How deep schemas may lie in each other, and how long one text about them may get.
_MAX_SCHEMAS, _MAX_ALL_SCHEMAS, _MAX_DEPTH, _MAX_TEXT = 1000, 5000, 60, 4000
_DEFAULT = "default: "


def sanitize_schema_for_gemini(schema: Any) -> Any:
    """*schema* without what Gemini refuses; what is no schema comes back as it is."""
    return _written(_Reader(schema).read(schema, ("#",))) if isinstance(schema, dict) else schema


class _Reader:
    def __init__(self, root: dict[str, Any]) -> None:
        self._root = root
        self._schemas_left, self._all_left = _MAX_SCHEMAS, _MAX_ALL_SCHEMAS
        self._depth = 0
        self._in_a_parameter = False

    def read(self, schema: Any, inside: tuple[str, ...]) -> _Node:
        """*inside*: the references being replaced; one of them again is a schema that contains itself."""
        if not isinstance(schema, dict) or self._depth >= _MAX_DEPTH:
            return {}  # `true`: anything
        self._schemas_left -= 1
        self._all_left -= 1
        self._depth += 1
        try:
            return self._read(schema, inside)
        finally:
            self._depth -= 1

    def _read(self, schema: dict[str, Any], inside: tuple[str, ...]) -> _Node:
        node = {key: schema[key] for key, kinds in _KEPT.items() if isinstance(schema.get(key), kinds)}
        kinds = _kinds(node.pop("type", None))
        if "null" in kinds:
            node["nullable"] = True
            kinds.remove("null")
            if not kinds:
                node["kinds"] = []
        if "const" in schema:
            node["enum"] = [schema["const"]]
        if len(kinds) > 1 and "enum" not in node:
            return self._read(_split(schema, kinds), inside)
        if kinds:
            node["type"] = "string" if "enum" in node and "string" in kinds else kinds[0]
        node["words"] = [f"{word}: {_text(schema[key])}" for key, (word, _) in _LIMITS.items()
                         if key in schema and not (key == "default" and "const" in schema)]
        if schema.get("uniqueItems") is True:
            node["words"].append("unique items")
        if node.get("type") == "string" and isinstance(schema.get("format"), str):
            node["words"].append(f"format: {schema['format']}")
        _take_enum(node)
        if "required" in node:
            node["required"] = [name for name in node["required"] if isinstance(name, str)]
        if "properties" in node:
            node.setdefault("type", "object")
            node["properties"] = {name: self._read_property(value, inside)
                                  for name, value in node["properties"].items()}
        self._take_items(node, schema, inside)
        for part in self._parts(schema, node, inside):
            _take_in(node, part)
        return node

    def _read_property(self, schema: Any, inside: tuple[str, ...]) -> _Node:
        if self._in_a_parameter:
            return self.read(schema, inside)
        self._schemas_left, self._in_a_parameter = min(_MAX_SCHEMAS, self._all_left), True
        try:
            return self.read(schema, inside)
        finally:
            self._in_a_parameter = False

    def _take_items(self, node: _Node, schema: dict[str, Any], inside: tuple[str, ...]) -> None:
        items = schema.get("prefixItems", node.pop("items", None))
        if isinstance(items, list):  # a schema per position, where Gemini has one for all
            places = [self.read(item, inside) for item in items]
            node["items"] = _union(places) if places else {}
            if any(place != places[0] for place in places):
                node["words"].append(f"by position: [{_short(', '.join(map(_outline, places)))}]")
        elif items is not None:
            node["items"] = self.read(items, inside)
        if "items" in node:
            node.setdefault("type", "array")

    def _parts(self, schema: dict[str, Any], node: _Node, inside: tuple[str, ...]) -> Iterator[_Node]:
        """What the *node* of *schema* takes in: the definition it refers to, all of ``allOf``, its choices."""
        if isinstance(reference := schema.get("$ref"), str) and isinstance(target := self._target(reference), dict):
            if reference in inside or self._schemas_left < 1:
                yield self.read({**({"type": "object"} if "properties" in target else {}),
                                 **{key: target[key] for key in ("type", "description") if key in target}}, inside)
            else:
                yield self.read(target, (*inside, reference))
        yield from (self.read(part, inside) for part in _dicts(schema.get("allOf")))
        for key in ("anyOf", "oneOf"):
            if options := _dicts(schema.get(key)):
                yield self._choice(options, None if "kinds" in node else node.get("type"), inside)

    def _choice(self, options: list[dict[str, Any]], kind: Optional[str], inside: tuple[str, ...]) -> _Node:
        """One node that takes what any of *options* takes, and each of them in words; *kind* is the type all have."""
        read = [(option, self.read(option, inside)) for option in _flat(options) if option.get("not") != {}]
        real = [option for option, node in read if node.get("kinds") != []]
        nullable = {"nullable": True} if len(real) < len(read) else {}
        if real and all("const" in option and _VALUE.issuperset(option) for option in real):
            node = self.read({"type": [kind for option in real for kind in _kinds(option.get("type"))],
                              "enum": [option["const"] for option in real]}, inside)
            node["words"] += [f"{_text(option['const'])}: {option['description']}" for option in real
                              if isinstance(option.get("description"), str)]
            return {**node, **nullable}
        nodes = [node for _, node in read if node.get("kinds") != []]
        if not nodes:
            return {**nullable, "kinds": []} if nullable else {}
        for node in nodes if kind else ():
            node.setdefault("type", kind)
        node = _union(nodes)
        if any(other != nodes[0] for other in nodes):
            node.pop("description", None)  # each option's stands in the outline
            if not all(other.keys() <= {"type", "enum", "words", "nullable"} and "enum" in other
                       and not other["words"] for other in nodes):
                node["choice"] = [_short(" | ".join(dict.fromkeys(
                    _outline(other, described=other.get("type") != node.get("type"), first=True) for other in nodes)))]
        return {**node, **nullable}

    def _target(self, reference: str) -> Any:
        if reference != "#" and not reference.startswith("#/"):
            return None  # another document, or an anchor
        node: Any = self._root
        for name in reference.removeprefix("#").split("/")[1:]:
            name = unquote(name).replace("~1", "/").replace("~0", "~")
            if isinstance(node, list):
                node = node[int(name)] if name.isdecimal() and len(name) < 9 and int(name) < len(node) else None
            else:
                node = node.get(name) if isinstance(node, dict) else None
        return node


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [part for part in value if isinstance(part, dict)] if isinstance(value, list) else []


def _flat(options: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """*options*, those of one that is nothing but a choice in its place."""
    waiting = options[::-1]
    while waiting:
        option = waiting.pop()
        if option.keys() in ({"anyOf"}, {"oneOf"}):
            waiting += _dicts(*option.values())[::-1]
        else:
            yield option


def _kinds(value: Any) -> list[str]:
    """The names in a ``type``, each once; Gemini's own spelling has capitals."""
    return list(dict.fromkeys(kind.lower() for kind in (value if isinstance(value, list) else [value])
                              if isinstance(kind, str)))


def _split(schema: dict[str, Any], kinds: list[str]) -> dict[str, Any]:
    """A *schema* of several types as a choice, each type with the keywords that are its own."""
    own = {**{key: (kind,) for key, kind in _ONLY_FOR.items()}, "prefixItems": _ARRAY, "uniqueItems": _ARRAY,
           **{key: of for key, (_, of) in _LIMITS.items() if of}}
    options = [{"type": kind, **{key: schema[key] for key, of in own.items() if key in schema and kind in of}}
               for kind in kinds]
    shared = {key: value for key, value in schema.items() if key != "type" and key not in own}
    if "null" in _kinds(schema["type"]):
        shared["nullable"] = True
    return {**shared, "allOf": [*_dicts(schema.get("allOf")), {"anyOf": options}]}


def _take_enum(node: _Node) -> None:
    """Gemini's ``enum`` is a list of strings; other values are said."""
    values = node.pop("enum", None)
    if values is None:
        return
    if None in values:
        node["nullable"] = True
        values = [value for value in values if value is not None]
        if not values:
            node.pop("type", None)
            node["kinds"] = []
            return
    if node.get("type") != "string" and ("type" in node or not all(isinstance(value, str) for value in values)):
        node["words"].append(f"one of: {', '.join(map(_text, values))}")
        return
    if values:
        node["type"] = "string"
        node["enum"] = _unique(map(_text, values))


def _take_in(node: _Node, part: _Node) -> None:
    """Add to *node* what *part* asks for as well; where only one can speak, a description or a default, *node* does."""
    own = _asks_itself(node) or _asks_itself(part)
    for key, value in part.items():
        if key == "properties":
            mine = node.get(key, {})
            node[key] = {**value, **{name: _both(mine[name], value[name]) if name in value else mine[name]
                                     for name in mine}}
        elif key == "items" and key in node:
            node[key] = _both(node[key], value)
        elif key == "enum" and key in node:
            node[key] = [item for item in node[key] if item in value] or node[key]
        elif key in ("required", "words", "choice"):
            mine = node.get(key, ())
            node[key] = [*mine, *(item for item in value if item not in mine and not (
                key == "words" and item.startswith(_DEFAULT) and any(word.startswith(_DEFAULT) for word in mine)))]
        else:
            node.setdefault(key, value)
    if own and "choice" in node:
        node["own"] = True


def _both(node: _Node, part: _Node) -> _Node:
    node = dict(node)
    _take_in(node, part)
    return node


def _asks_itself(node: _Node) -> bool:
    """Whether *node* asks for more than its choices do."""
    return "own" in node or ("choice" not in node and any(key in node for key in _ONLY_FOR))


def _union(nodes: list[_Node]) -> _Node:
    """A node for what any of *nodes* takes; of several types it has the first one's."""
    if all(node == nodes[0] for node in nodes):
        return dict(nodes[0])
    kinds = _unique(kind for node in nodes for kind in node.get("kinds", (node.get("type"),)))
    alike = [node for node in nodes if node.get("type") == nodes[0].get("type")]
    # What the type's other options need not have: an option may be of that type beside its own, or of any.
    strict = all(node in alike or not {None, nodes[0].get("type")}.intersection(node.get("kinds", (node.get("type"),)))
                 for node in nodes)
    # A limit is one only where every option has it.
    result: _Node = {"words": [word for word in nodes[0].get("words", ())
                               if all(word in node.get("words", ()) for node in nodes)]}
    if "type" in nodes[0]:
        result["type"] = nodes[0]["type"]
    if len(kinds) > 1:
        result["kinds"] = kinds
    if any(node.get("nullable") for node in nodes):
        result["nullable"] = True
    if strict and all("enum" in node for node in alike):
        result["enum"] = _unique(value for node in alike for value in node["enum"])
    if names := _unique(name for node in alike for name in node.get("properties", ())):
        result["properties"] = {name: _union([node["properties"][name] for node in alike
                                              if name in node.get("properties", ())]) for name in names}
    if required := [name for name in nodes[0].get("required", ())
                    if strict and all(name in node.get("required", ()) for node in alike)]:
        result["required"] = required
    if items := [node["items"] for node in alike if "items" in node]:
        result["items"] = _union(items)
    if said := _unique(node["description"] for node in nodes if "description" in node):
        result["description"] = " | ".join(said)
    return result


def _unique(values: Iterable[Any]) -> list[Any]:
    return list(dict.fromkeys(values))


def _outline(node: _Node, described: bool = False, first: bool = False) -> str:
    """*node* on one line, in TypeScript's notation.

    *described*: with the descriptions of what it holds, where they stand nowhere else; the *first* level always has
    its own.
    """
    if "choice" in node:
        asked = [*node["choice"]]
        if "own" in node:
            asked.insert(0, _outline({key: node[key] for key in ("type", *_ONLY_FOR) if key in node}, described))
        text = asked[0] if len(asked) == 1 else " & ".join(f"({one})" if " | " in one else one for one in asked)
    elif "enum" in node:
        text = " | ".join(json.dumps(value, ensure_ascii=False) for value in node["enum"])
    elif names := _unique([*node.get("properties", ()), *node.get("required", ())]):
        fields = []
        for name in names:
            kind = _outline(node.get("properties", {}).get(name, {}), described)
            fields.append(f"{name}{'' if name in node.get('required', ()) else '?'}"
                          f"{'' if kind == 'anything' else f': {kind}'}")
        text = f"{{{', '.join(fields)}}}"
    elif node.get("items"):
        kind = _outline(node["items"], described)
        one = kind.isalpha() or (kind.startswith("{") and kind.endswith("}") and "choice" not in node["items"])
        text = f"{kind}[]" if one else f"({kind})[]"
    else:
        text = node.get("type", "anything")
    more = [node["description"]] if (described or first) and "description" in node else []
    more += node.get("words", ())
    return f"{text} ({', '.join(more)})" if more else text


def _written(node: _Node) -> dict[str, Any]:
    """*node* as Gemini takes it: a keyword only beside its type, a list with its items."""
    kind = node.get("type")
    schema = {key: node[key] for key in _KEPT if key in node and _ONLY_FOR.get(key, kind) == kind}
    if "properties" in schema:
        schema["properties"] = {name: _written(value) for name, value in schema["properties"].items()}
    if "required" in schema:  # a name without a property is refused
        schema["required"] = _unique(name for name in schema["required"] if name in schema.get("properties", ()))
        if not schema["required"]:
            del schema["required"]
    if kind == "array":
        schema["items"] = _written(node.get("items", {}))
    words = [*node.get("words", ()), *(f"one of: {choice}" for choice in node.get("choice", ()))]
    if "" in schema.get("enum", ()):  # refused in an enum
        named = [value for value in schema.pop("enum") if value]
        schema.update({"enum": named} if named else {})
        words.append('or ""' if named else 'only ""')
    if words:
        said = f"({', '.join(words)})"
        schema["description"] = f"{node['description']} {said}" if node.get("description") else said
    return schema


def _short(text: str) -> str:
    return text if len(text) <= _MAX_TEXT else f"{text[:_MAX_TEXT]}…"


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
