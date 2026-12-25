"""One reading of yes/no and number arguments for every plugin.

Plugins kept their own copies and they disagreed: "on" was false in some and
true in others, "null" was TRUE in one (any non-empty text), YAML `.inf`
crashed a plugin's __init__ with OverflowError, `limit: "20.0"` failed with a
bare int() message.
"""
import math

import pytest

from agent_system.utils.params import (
    as_bool, as_float, as_int, as_list, as_restriction, bool_param, flag_param, name_list, typed_params,
)


class TestNameList:
    @pytest.mark.parametrize("value", [{"coder": None}, [{"coder": None}], 5, ["coder", 5], ["coder", None]],
                             ids=["{coder}", "- coder:", "5", "- 5", "a dash alone"])
    def test_what_is_no_name_is_refused_with_the_key_and_the_way_out(self, value):
        """Taken along, it matches nobody: a blocked agent runs."""
        with pytest.raises(ValueError, match="^blocked_agents: .* is no name -- write a list"):
            name_list(value, "blocked_agents")

    def test_names_are_a_list_one_may_stand_there_bare(self):
        given = ["a", "b*"]
        assert name_list(given, "k") == given and name_list("a*", "k") == ["a*"] and name_list(None, "k") == []


class TestAsRestriction:
    @pytest.mark.parametrize("value, on", [("", True), ("  ", True), ("true", True), (True, True), ("false", False),
                                           (False, False), (0, False)])
    def test_blank_text_restricts_whatever_the_default(self, value, on):
        assert as_restriction(value, name="read_only") is on and as_restriction(value, True, name="read_only") is on

    def test_not_written_is_the_default(self):
        assert as_restriction(None, name="k") is False and as_restriction(None, True, name="k") is True

    def test_what_is_neither_is_refused_by_name(self):
        with pytest.raises(ValueError, match="^read_only: "):
            as_restriction("sometimes", name="read_only")


class TestAsBool:
    @pytest.mark.parametrize("value", [True, 1, 1.0, "true", "TRUE", " yes ", "on", "1"])
    def test_true_values(self, value):
        assert as_bool(value) is True

    @pytest.mark.parametrize("value", [False, 0, "false", "No", "off", "0"])
    def test_false_values(self, value):
        assert as_bool(value, True) is False

    @pytest.mark.parametrize("value", [None, "", "  "])
    def test_missing_is_the_default(self, value):
        assert as_bool(value, True) is True
        assert as_bool(value, False) is False

    @pytest.mark.parametrize("value", ["null", "maybe", 2, [1]])
    def test_unusable_text_is_the_default_not_true(self, value):
        assert as_bool(value, False) is False

    def test_strict_names_the_parameter(self):
        with pytest.raises(ValueError, match="append"):
            as_bool("maybe", name="append", strict=True)

    def test_bool_param_raises_and_flag_param_defaults(self):
        with pytest.raises(ValueError, match="force"):
            bool_param({"force": "maybe"}, "force")
        assert flag_param({"force": "maybe"}, "force") is False
        assert flag_param({"force": "on"}, "force") is True


class TestAsInt:
    @pytest.mark.parametrize("value,expected", [
        (5, 5), (5.0, 5), ("5", 5), (" 20.0 ", 20), ("-3", -3), (10**30, 10**30)])
    def test_whole_numbers(self, value, expected):
        assert as_int(value, None) == expected

    @pytest.mark.parametrize("value", [True, False, 2.5, "2.5", "ten", math.inf, math.nan,
                                       "inf", "1e400", [1]])
    def test_unusable_is_the_default(self, value):
        assert as_int(value, 7) == 7

    def test_huge_integer_text_keeps_precision(self):
        assert as_int(str(2**60 + 1), None) == 2**60 + 1

    def test_clamped_but_default_is_not(self):
        assert as_int(500, 0, low=1, high=100) == 100
        assert as_int(-5, 0, low=1, high=100) == 1
        assert as_int(None, None, low=1, high=100) is None

    def test_strict_names_the_parameter(self):
        with pytest.raises(ValueError, match="limit"):
            as_int("ten", 1, name="limit", strict=True)


class TestAsFloat:
    def test_finite_numbers(self):
        assert as_float("2.5", None) == 2.5
        assert as_float(3, None, high=2.0) == 2.0

    @pytest.mark.parametrize("value", [True, "nan", math.inf, "x"])
    def test_unusable_is_the_default(self, value):
        assert as_float(value, 1.5) == 1.5


class TestAsList:
    @pytest.mark.parametrize("value", ["pytest *", 5, {"a": 1}])
    def test_a_bare_value_is_a_list_of_one(self, value):
        """`list("pytest *")` holds `*`: an allow list written without brackets allowed everything."""
        assert as_list(value) == [value]

    @pytest.mark.parametrize("value", [["a", "b"], ("a", "b"), iter(["a", "b"])], ids=["list", "tuple", "iterator"])
    def test_a_list_keeps_its_entries(self, value):
        assert as_list(value) == ["a", "b"]

    def test_nothing_set_is_an_empty_list_of_its_own(self):
        given = ["a"]
        assert as_list(None) == [] and as_list(given) is not given


BOOLEAN, INTEGER, NUMBER, STRING, ARRAY, OBJECT = (
    {"type": kind} for kind in ("boolean", "integer", "number", "string", "array", "object"))


@pytest.mark.parametrize("schema,sent,read", [
    (BOOLEAN, "false", False), (BOOLEAN, " True", True), (BOOLEAN, "no", False), (BOOLEAN, "1", True),
    (INTEGER, "20", 20), (INTEGER, "20.0", 20), (INTEGER, 20.0, 20), (INTEGER, "-3", -3),
    (NUMBER, "0.5", 0.5), (NUMBER, "5", 5), (NUMBER, "1e3", 1000.0),
    (ARRAY, '["a", 1]', ["a", 1]), (OBJECT, '{"a": "1"}', {"a": "1"}),
    ({"type": "array", "items": INTEGER}, ["1", 2, "x"], [1, 2, "x"]),
    ({"type": "array", "items": {"type": "object", "properties": {"on": BOOLEAN}}}, '[{"on": "false", "off": "false"}]',
     [{"on": False, "off": "false"}]),
    ({"type": "object", "properties": {"deep": {"type": "object", "properties": {"n": INTEGER}}}},
     {"deep": '{"n": "7"}'}, {"deep": {"n": 7}}),
    # anyOf that only says which parameters belong together: the declared types hold beside it
    ({"type": "object", "properties": {"n": INTEGER}, "anyOf": [{"required": ["n"]}]}, {"n": "7"}, {"n": 7}),
])
def test_an_argument_is_read_in_its_declared_type(schema, sent, read):
    got = typed_params({"value": sent}, {"type": "object", "properties": {"value": schema}})["value"]
    assert (got, type(got)) == (read, type(read))


@pytest.mark.parametrize("schema,sent", [
    (BOOLEAN, "maybe"), (BOOLEAN, ""), (BOOLEAN, 1), (BOOLEAN, None), (BOOLEAN, "[1]"),
    (INTEGER, "20.5"), (INTEGER, 20.5), (INTEGER, "007"), (INTEGER, "1_000"), (INTEGER, "true"), (INTEGER, True),
    (INTEGER, ""), (INTEGER, "1e400"), (INTEGER, float("inf")),
    (NUMBER, "NaN"), (NUMBER, "Infinity"), (NUMBER, "1e400"), (NUMBER, "about 5"), (NUMBER, "false"),
    (STRING, "false"), (STRING, "5"), (STRING, "[1]"), (STRING, 5),
    (ARRAY, "a, b"), (ARRAY, '{"a": 1}'), (ARRAY, '"a"'), pytest.param(ARRAY, "[" * 100_000, id="too deep"),
    (OBJECT, "[1]"), (OBJECT, "{a: 1}"),
    ({"type": ["integer", "null"]}, "5"), ({"anyOf": [INTEGER, STRING]}, "5"), ({"$ref": "#/$defs/n"}, "5"),
    ({}, "5"), (None, "5"), ({"type": "array", "items": [INTEGER]}, ["5"]),
])
def test_what_is_no_plain_value_of_its_type_stays_for_the_tool_to_judge(schema, sent):
    got = typed_params({"value": sent}, {"type": "object", "properties": {"value": schema}})["value"]
    assert got is sent or (got, type(got)) == (sent, type(sent))


def test_undeclared_arguments_stay_and_what_was_sent_is_not_changed():
    sent = {"on": "false", "rows": [{"n": "1"}], "extra": "true"}
    schema = {"type": "object", "properties": {"on": BOOLEAN, "rows": {"type": "array", "items": {
        "type": "object", "properties": {"n": INTEGER}}}}}

    assert typed_params(sent, schema) == {"on": False, "rows": [{"n": 1}], "extra": "true"}
    assert sent == {"on": "false", "rows": [{"n": "1"}], "extra": "true"}
    assert typed_params(sent, None) == sent and typed_params(sent, {}) == sent


@pytest.mark.parametrize("schema", [
    {"type": "object", "properties": ["on"]}, {"type": "object", "properties": "on"},
    {"type": "object", "properties": {"on": ["boolean"]}},
    {"type": "object", "properties": {"on": {"type": "object", "properties": ["n"]}}}])
def test_a_malformed_schema_of_an_external_tool_leaves_the_arguments_alone(schema):
    for sent in ({"on": "false"}, {"on": {"n": "1"}}):
        assert typed_params(sent, schema) == sent
