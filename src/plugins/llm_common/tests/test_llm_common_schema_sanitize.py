"""What a tool's JSON Schema becomes for Gemini: nothing it refuses, and nothing lost without a word."""
import copy

import pytest

from plugins.llm_common.schema_sanitize import sanitize_schema_for_gemini as clean

ITEM = {"type": "object", "properties": {"id": {"type": "integer", "minimum": 1}}, "required": ["id"]}
CLEAN_ITEM = {"type": "object", "properties": {"id": {"type": "integer", "description": "(min: 1)"}}, "required": ["id"]}


@pytest.mark.parametrize("schema, expected", [
    # one type
    ({"type": ["object", "null"]}, {"type": "object", "nullable": True}),
    ({"type": ["null", "string", "integer"]}, {"type": "string", "nullable": True, "description": "(one of: string | integer)"}),
    ({"type": ["string", "array"], "items": {"type": "string"}, "maxItems": 3, "description": "Path."},
     {"type": "string", "description": "Path. (one of: string | string[] (max items: 3))"}),
    ({"type": ["object", "string"], "properties": {"id": {"type": "string"}}, "required": ["id"], "maxLength": 9},
     {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"],
      "description": "(one of: {id: string} | string (max length: 9))"}),
    ({"type": ["integer", "string"], "enum": [1, "all"]}, {"type": "string", "enum": ["1", "all"]}),
    ({"type": ["null"]}, {"nullable": True}),
    # an enum of strings
    ({"type": "string", "enum": ["a", None]}, {"type": "string", "enum": ["a"], "nullable": True}),
    ({"type": "string", "enum": ["1", 2, True]}, {"type": "string", "enum": ["1", "2", "true"]}),
    ({"type": "integer", "enum": [1, 2]}, {"type": "integer", "description": "(one of: 1, 2)"}),
    ({"type": "integer", "enum": ["1", "2"]}, {"type": "integer", "description": "(one of: 1, 2)"}),
    ({"enum": [None]}, {"nullable": True}),
    ({"enum": ["", "a"]}, {"type": "string", "enum": ["a"], "description": '(or "")'}),
    ({"enum": [""]}, {"type": "string", "description": '(only "")'}),
    ({"const": "a"}, {"type": "string", "enum": ["a"]}),
    # keywords Gemini does not know
    ({"type": "string", "x-order": 1, "title": "T"}, {"type": "string"}),
    ({"type": "STRING", "format": "date"}, {"type": "string", "description": "(format: date)"}),
    ({"type": "integer", "format": "int64"}, {"type": "integer"}),
    ({"type": "object", "propertyNames": {"pattern": "^a"}, "additionalProperties": False}, {"type": "object"}),
    ({"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}]},
     {"type": "array", "items": {"type": "string"}, "description": "(by position: [string, integer])"}),
    ({"type": "array", "items": [{"type": "string"}]}, {"type": "array", "items": {"type": "string"}}),
    ({"type": "array", "items": True}, {"type": "array", "items": {}}),
    ({"type": "array"}, {"type": "array", "items": {}}),
    ({"items": {"type": "string"}}, {"type": "array", "items": {"type": "string"}}),
    ({"type": "string", "items": {"type": "string"}, "properties": {}, "required": ["a"]}, {"type": "string"}),
    ({"type": "object", "properties": {"any": True}}, {"type": "object", "properties": {"any": {}}}),
    # limits are said
    ({"type": "string", "description": "Name.", "maxLength": 5, "default": None},
     {"type": "string", "description": "Name. (max length: 5, default: null)"}),
    ({"type": "array", "items": {}, "uniqueItems": True}, {"type": "array", "items": {}, "description": "(unique items)"}),
    # choices
    ({"anyOf": [{"type": "integer", "minimum": 1}, {"type": "null"}], "description": "Page."},
     {"type": "integer", "nullable": True, "description": "Page. (min: 1)"}),
    ({"oneOf": [{"type": "null"}, {"type": "string"}, {"type": "array"}]},
     {"type": "string", "nullable": True, "description": "(one of: string | array)"}),
    ({"anyOf": [{"type": "number"}, {"type": ["string", "null"]}]},
     {"type": "number", "nullable": True, "description": "(one of: number | string)"}),
    ({"anyOf": [{"not": {}}, {"type": "string"}]}, {"type": "string"}),
    ({"anyOf": [{"type": "integer", "description": "Line number."}, {"type": "string", "description": "Heading."}]},
     {"type": "integer", "description": "(one of: integer (Line number.) | string (Heading.))"}),
    ({"anyOf": [{"type": "string"}, {"type": "object", "properties": {"n": {"type": "integer", "maximum": 9,
                                                                            "description": "How many."}}}]},
     {"type": "string", "description": "(one of: string | {n?: integer (How many., max: 9)})"}),
    ({"oneOf": [{"const": "a"}, {"const": "b"}]}, {"type": "string", "enum": ["a", "b"]}),
    ({"oneOf": [{"const": "a", "type": ["string"], "default": "a"}, {"const": "b", "type": ["string"]}]},
     {"type": "string", "enum": ["a", "b"]}),
    ({"oneOf": [{"const": 1, "type": "integer", "description": "On."}, {"const": 0, "type": "integer"}]},
     {"type": "integer", "description": "(one of: 1, 0, 1: On.)"}),
    ({"anyOf": [{"enum": ["a"]}, {"type": "null"}]}, {"type": "string", "enum": ["a"], "nullable": True}),
    ({"anyOf": [{"enum": ["a"]}, {"enum": ["b", "a"]}]}, {"type": "string", "enum": ["a", "b"]}),
    ({"anyOf": [{"enum": ["a"]}, {"type": "string"}]}, {"type": "string", "description": '(one of: "a" | string)'}),
    ({"type": ["array", "string"], "items": {"type": ["string", "integer"]}},
     {"type": "array", "items": {"type": "string", "description": "(one of: string | integer)"},
      "description": "(one of: (string | integer)[] | string)"}),
    ({"anyOf": [{"type": "integer", "minimum": 3}, {"type": "array", "items": {"type": "integer"}}]},
     {"type": "integer", "description": "(one of: integer (min: 3) | integer[])"}),
    ({"anyOf": [{"type": "null"}]}, {"nullable": True}),
    *(({"anyOf": [null, {"type": "string"}]}, {"type": "string", "nullable": True}) for null in (
        {"enum": [None]}, {"const": None}, {"type": ["null"]}, {"type": "null", "description": "No value."},
        {"type": "string", "enum": [None]})),
    ({"anyOf": [{"type": "null"}, {"$ref": "#/$defs/No"}, {"enum": [""]}, {"enum": ["a"]}], "$defs": {"No": {"type": "null"}}},
     {"type": "string", "enum": ["a"], "nullable": True, "description": '(or "")'}),
    ({"anyOf": [{"type": "string", "maxLength": 5, "nullable": False}, {"type": "string", "nullable": False}]},
     {"type": "string", "description": "(one of: string (max length: 5) | string)"}),
    ({"anyOf": [{"enum": ["auto"]}, {"type": ["integer", "string"]}]},
     {"type": "string", "description": '(one of: "auto" | integer | string)'}),
    ({"type": "integer", "anyOf": [{"enum": [1, 2]}, {"minimum": 10}]},
     {"type": "integer", "description": "(one of: integer (one of: 1, 2) | integer (min: 10))"}),
    ({"anyOf": [{"type": "array", "items": {"anyOf": [ITEM, {"type": "string"}]}}, {"type": "string"}]},
     {"type": "array", "items": {**CLEAN_ITEM, "description": "(one of: {id: integer (min: 1)} | string)"},
      "description": "(one of: ({id: integer (min: 1)} | string)[] | string)"}),
    ({"anyOf": [{"type": "array", "items": {"anyOf": [ITEM, {"type": "object", "properties": {"name": {}}}]}}, {"type": "null"},
                {"type": "string"}]},
     {"type": "array", "nullable": True, "items": {
         "type": "object", "properties": {**CLEAN_ITEM["properties"], "name": {}},
         "description": "(one of: {id: integer (min: 1)} | {name?})"},
      "description": "(one of: ({id: integer (min: 1)} | {name?})[] | string)"}),
    ({"anyOf": [ITEM, {"anyOf": [{"type": "string"}, {"type": "object", "properties": {"name": {}}}]}]},
     {"type": "object", "properties": {**CLEAN_ITEM["properties"], "name": {}},
      "description": "(one of: {id: integer (min: 1)} | string | {name?})"}),
    ({"anyOf": [ITEM, {"description": "Any."}]},
     {"type": "object", "properties": CLEAN_ITEM["properties"], "description": "(one of: {id: integer (min: 1)} | anything (Any.))"}),
    ({"anyOf": [{"type": "string"}, {"type": "integer"}], "oneOf": [{"minimum": 3}, {"maxLength": 1}]},
     {"type": "string", "description":
      "(one of: string | integer, one of: anything (min: 3) | anything (max length: 1))"}),
    # what several parts say of one property
    ({"type": "object", "properties": {"limit": {"type": "integer"}}, "allOf": [{"properties": {"limit": {"maximum": 100}}}]},
     {"type": "object", "properties": {"limit": {"type": "integer", "description": "(max: 100)"}}}),
    ({"items": {"type": "string"}, "allOf": [{"items": {"maxLength": 3}}]},
     {"type": "array", "items": {"type": "string", "description": "(max length: 3)"}}),
    ({"enum": ["a", "b"], "allOf": [{"enum": ["b", "c"]}]}, {"type": "string", "enum": ["b"]}),
    ({"$ref": "#/$defs/Color", "default": "red", "$defs": {"Color": {"type": "string", "default": "blue"}}},
     {"type": "string", "description": "(default: red)"}),
    ({"allOf": [ITEM, {"properties": {"name": {"type": "string"}}, "required": ["name", "id"]}]},
     {**CLEAN_ITEM, "properties": {**CLEAN_ITEM["properties"], "name": {"type": "string"}}, "required": ["id", "name"]}),
    # references
    ({"type": "array", "items": {"$ref": "#/$defs/Item"}, "$defs": {"Item": ITEM}}, {"type": "array", "items": CLEAN_ITEM}),
    ({"$ref": "#/definitions/a~1b", "description": "Mine.", "definitions": {"a/b": {"type": "string", "description": "Its."}}},
     {"type": "string", "description": "Mine."}),
    ({"$ref": "#/$defs/A%3CB%3E", "$defs": {"A<B>": {"type": "string"}}}, {"type": "string"}),
    ({"$ref": "#/$defs/A/anyOf/1", "$defs": {"A": {"anyOf": [{}, {"type": "string"}]}}}, {"type": "string"}),
    ({"$ref": "#/$defs/A/anyOf/2", "$defs": {"A": {"anyOf": [{}, {"type": "string"}]}}}, {}),
    ({"$ref": "#/$defs/Gone"}, {}),
    ({"type": "object", "properties": {"a": {"$ref": "#anchor"}}}, {"type": "object", "properties": {"a": {}}}),
    ({"type": "object", "properties": {"a": {}}, "required": ["a", "b", "a"]},
     {"type": "object", "properties": {"a": {}}, "required": ["a"]}),
    ({"type": "object", "properties": {"a": {}}, "required": []}, {"type": "object", "properties": {"a": {}}}),
    ({"$ref": "#/anyOf/" + "1" * 5000, "anyOf": [{"type": "string"}]}, {"type": "string"}),
    ({"$ref": "other.json#/$defs/Item", "$defs": {"Item": ITEM}}, {}),
    ({"type": "object", "properties": {"child": {"$ref": "#"}}},
     {"type": "object", "properties": {"child": {"type": "object"}}}),
    # values that are none for their keyword
    ({"type": ["string", ["x"]], "description": ["a"], "enum": "a"}, {"type": "string"}),
    ({"type": "object", "properties": None, "anyOf": None, "allOf": {"type": "string"}}, {"type": "object"}),
    ({**ITEM, "required": True, "allOf": [{"required": ["id"]}, {"required": None}]}, CLEAN_ITEM),
    ({**ITEM, "required": ["id", "gone", ["id"]]}, CLEAN_ITEM),
], ids=lambda value: str(value)[:60])
def test_what_gemini_takes(schema, expected):
    given = copy.deepcopy(schema)
    assert clean(schema) == expected
    assert schema == given, "the caller's schema was changed"


def test_parameters_named_like_keywords_are_parameters():
    named = {name: {"type": "string"} for name in ("format", "title", "pattern", "type", "default")}
    schema = {"type": "object", "properties": named, "required": list(named)}
    assert clean(schema) == schema
    assert clean({"anyOf": [schema, {"type": "null"}]}) == {**schema, "nullable": True}


BY_ID = {"type": "object", "properties": {"id": {"type": "string"}, "depth": {"type": "integer"}}, "required": ["id"]}
BY_URL = {"type": "object", "properties": {"url": {"type": "string"}, "depth": {"type": "integer"}},
          "required": ["url", "depth"], "description": "A page."}


@pytest.mark.parametrize("options, defs", [
    ([BY_ID, BY_URL], {}), ([{"$ref": "#/$defs/ById"}, {"$ref": "#/$defs/ByUrl"}], {"ById": BY_ID, "ByUrl": BY_URL})])
def test_a_choice_of_objects_takes_each_of_them(options, defs):
    schema = {"type": "object", "properties": {"target": {"anyOf": options}}, "$defs": defs}
    assert clean(schema)["properties"]["target"] == {
        "type": "object", "properties": {"id": {"type": "string"}, "depth": {"type": "integer"}, "url": {"type": "string"}},
        "description": "(one of: {id: string, depth?: integer} | {url: string, depth: integer} (A page.))"}


def test_objects_told_apart_by_a_field_keep_all_its_values():
    kinds = [{"type": "object", "properties": {"kind": {"const": kind, "description": f"Is {kind}."}, "size": size},
              "required": ["kind"]} for kind, size in (("a", {"type": "integer"}), ("b", {"type": "string"}))]
    assert clean({"oneOf": kinds}) == {
        "type": "object", "required": ["kind"],
        "properties": {"kind": {"type": "string", "enum": ["a", "b"], "description": "Is a. | Is b."},
                       "size": {"type": "integer"}},
        "description": '(one of: {kind: "a", size?: integer} | {kind: "b", size?: string})'}


def test_options_that_differ_further_in_are_told_apart():
    def options(shape):
        return [shape({"type": "object", "properties": {name: {"type": "string"}}, "required": [name]})
                for name in ("id", "url")]

    lists = clean({"anyOf": options(lambda item: {"type": "array", "items": item})})
    assert lists["description"] == "(one of: {id: string}[] | {url: string}[])"
    assert lists["items"] == {"type": "object", "properties": {"id": {"type": "string"}, "url": {"type": "string"}}}
    nested = clean({"anyOf": options(lambda item: {"type": "object", "properties": {"by": item}})})
    assert nested["description"] == "(one of: {by?: {id: string}} | {by?: {url: string}})"


def test_a_limit_of_one_option_is_not_said_of_all():
    kinds = [{"type": "object", "properties": {"kind": {"const": kind, "default": kind},
                                               "limit": {"type": "integer", "minimum": 1, **limit}}}
             for kind, limit in (("page", {"maximum": 10}), ("scroll", {}))]
    assert clean({"anyOf": kinds}) == {
        "type": "object", "properties": {"kind": {"type": "string", "enum": ["page", "scroll"]},
                                         "limit": {"type": "integer", "description": "(min: 1)"}},
        "description": '(one of: {kind?: "page", limit?: integer (min: 1, max: 10)} | '
                       '{kind?: "scroll", limit?: integer (min: 1)})'}


def test_a_choice_inside_a_choice_is_said_once():
    schema = {"type": "string"}
    for _ in range(12):
        schema = {"anyOf": [{"type": "object", "properties": {"a": schema}}, {"type": "integer"}]}
    assert len(str(clean(schema))) < 12 * 12 * 60


def test_one_of_two_parameters_requires_neither():
    schema = {"type": "object", "properties": {name: {"type": "string"} for name in ("id", "url", "mode")},
              "required": ["mode"], "anyOf": [{"required": ["id", "mode"]}, {"required": ["url", "mode"]}]}
    assert clean(schema) == {"type": "object", "properties": schema["properties"], "required": ["mode"],
                             "description": "(one of: {id, mode} | {url, mode})"}


@pytest.mark.parametrize("options", [
    [{"required": ["path"]}, {"type": "object", "required": ["url"]}],
    [{"type": "object", "required": ["url"]}, {"required": ["path"]}],
    [{"required": ["path"]}, {"anyOf": [{"type": "string"}, {"type": "object", "required": ["url"]}]}],
    [{"type": "object", "required": ["path"]}, {"description": "Or.", "anyOf": [{"type": "string"}, {"type": "object"}]}],
], ids=["untyped first", "untyped last", "in a choice", "beside a string"])
def test_what_one_option_requires_is_not_required_of_all(options):
    schema = {"properties": {name: {"type": "string"} for name in ("path", "url")}, "oneOf": options}
    assert "required" not in clean(schema)
    assert "required" not in clean({"properties": {"at": {"properties": schema["properties"], "oneOf": options}}}
                                   )["properties"]["at"]


def test_a_choice_inside_an_option_keeps_the_options_own_fields():
    move = {"type": "object", "required": ["op"], "properties": {
        "op": {"const": "move"}, "x": {"type": "integer"}, "name": {"type": "string"}},
            "oneOf": [{"required": ["x"]}, {"required": ["name"]}]}
    delete = {"type": "object", "properties": {"op": {"const": "delete"}}, "required": ["op"]}
    assert clean({"oneOf": [move, delete]})["description"] == (
        '(one of: {op: "move", x?: integer, name?: string} & ({x} | {name}) | {op: "delete"})')


@pytest.mark.parametrize("both", [
    lambda one, other: {"allOf": [{"oneOf": one}, {"oneOf": other}]}, lambda one, other: {"anyOf": one, "oneOf": other}],
    ids=["allOf", "anyOf and oneOf"])
def test_two_choices_are_both_said(both):
    named = [[{"required": [name]} for name in names] for names in (("id", "name"), ("from", "since"))]
    schema = {"type": "object", "properties": {name: {} for name in ("id", "name", "from", "since")}, **both(*named)}
    assert clean(schema)["description"] == "(one of: {id} | {name}, one of: {from} | {since})"


def test_a_definition_extended_for_each_kind_keeps_the_kinds_apart():
    pet = {"type": "object", "properties": {"kind": {"type": "string", "enum": ["cat", "dog"]}}, "required": ["kind"]}
    kinds = [{"allOf": [{"$ref": "#/$defs/Pet"}, {"properties": {"kind": {"const": kind}, field: {"type": "integer"}}}]}
             for kind, field in (("cat", "lives"), ("dog", "age"))]
    assert clean({"oneOf": kinds, "$defs": {"Pet": pet}})["description"] == (
        '(one of: {kind: "cat", lives?: integer} | {kind: "dog", age?: integer})')


def test_schemas_as_deep_as_a_chain_of_references_or_lists_can_make_them_are_cut():
    chain = {f"T{n}": {"$ref": f"#/$defs/T{n + 1}"} for n in range(500)}
    assert clean({"$ref": "#/$defs/T0", "$defs": chain}) == {}
    schema = {"type": "string"}
    for _ in range(600):
        schema = {"type": "array", "items": schema}
    assert len(str(clean(schema))) < 5000


def test_the_texts_about_nested_positions_stay_short():
    schema = {"type": "string"}
    for _ in range(12):
        schema = {"type": "array", "prefixItems": [schema, schema, {"type": "integer"}]}
    assert len(str(clean(schema))) < 50_000


def test_many_parameters_of_definitions_that_name_each_other_stay_small():
    names = [f"T{n}" for n in range(60)]
    every = {name: {"$ref": f"#/$defs/{name}"} for name in names}
    schema = {"type": "object", "properties": every,
              "$defs": {name: {"type": "object", "properties": every} for name in names}}
    assert len(str(clean(schema))) < 500_000


def test_where_a_schema_would_contain_itself_its_type_is_said():
    node = {"properties": {"kids": {"type": "array", "items": {"$ref": "#/$defs/Node"}}}}
    kids = clean({"$ref": "#/$defs/Node", "$defs": {"Node": node}})["properties"]["kids"]
    assert kids["items"] == {"type": "object"}


def test_a_schema_that_contains_itself_ends():
    node = {"type": "object", "properties": {"children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}}}
    inner = {"type": "array", "items": {"type": "object"}}
    assert clean({"$ref": "#/$defs/Node", "$defs": {"Node": node}}) == {
        "type": "object", "properties": {"children": inner}}
    tree = {"type": "array", "items": {"$ref": "#/$defs/Tree"}}
    assert clean({"$ref": "#/$defs/Tree", "$defs": {"Tree": tree}}) == {
        "type": "array", "items": {"type": "array", "items": {}}}


def test_definitions_that_name_each_other_do_not_multiply():
    names = [f"T{n}" for n in range(7)]
    every = {name: {"$ref": f"#/$defs/{name}"} for name in names}
    leaf = {"type": "object", "properties": {f"f{n}": {"type": "string"} for n in range(100)}}
    schema = {"type": "object", "properties": {"all": {"$ref": "#/$defs/T0"}},
              "$defs": {**{name: {"type": "object", "properties": {**every, "leaf": {"$ref": "#/$defs/Leaf"}}}
                           for name in names}, "Leaf": leaf}}
    assert len(str(clean(schema))) < 100_000


def test_a_parameter_with_many_definitions_leaves_the_others_theirs():
    names = [f"T{n}" for n in range(7)]
    every = {name: {"$ref": f"#/$defs/{name}"} for name in names}
    page = {"type": "object", "properties": {"order": {"$ref": "#/$defs/Order"}}}
    schema = {"type": "object", "properties": {"filter": {"$ref": "#/$defs/T0"}, "page": {"$ref": "#/$defs/Page"}},
              "$defs": {**{name: {"type": "object", "properties": every} for name in names}, "Page": page,
                        "Order": {"type": "string", "enum": ["asc", "desc"]}}}
    assert clean(schema)["properties"]["page"]["properties"]["order"]["enum"] == ["asc", "desc"]


def test_a_definition_used_often_is_there_each_time():
    fields = {**{f"p{n}": {"$ref": "#/$defs/Order"} for n in range(60)}, "last": {"$ref": "#/$defs/Page"}}
    schema = {"type": "object", "properties": {"all": {"type": "object", "properties": fields}},
              "$defs": {"Order": {"type": "string", "enum": ["asc"]},
                        "Page": {"type": "object", "properties": {"order": {"$ref": "#/$defs/Order"}}}}}
    read = clean(schema)["properties"]["all"]["properties"]
    order = {"type": "string", "enum": ["asc"]}
    assert read.pop("last") == {"type": "object", "properties": {"order": order}}
    assert list(read.values()) == [order] * 60


@pytest.mark.parametrize("value", [None, {}, "text"])
def test_what_is_no_schema_comes_back(value):
    assert clean(value) == value
