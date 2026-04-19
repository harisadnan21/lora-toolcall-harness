"""The parser must handle every format small models will emit."""

import pytest

from loraharness.infer.parse import parse_tool_call


@pytest.mark.parametrize(
    "text",
    [
        '{"tool_call": {"name": "get_weather", "arguments": {"location": "Austin"}}}',
        '```json\n{"tool_call": {"name": "get_weather", "arguments": {"location": "Austin"}}}\n```',
        '<tool_call>{"name": "get_weather", "arguments": {"location": "Austin"}}</tool_call>',
        '{"name": "get_weather", "arguments": {"location": "Austin"}}',
        # OpenAI choice-shape with stringified arguments
        '{"function": {"name": "get_weather", "arguments": "{\\"location\\": \\"Austin\\"}"}}',
        # Leading prose before the JSON
        'Sure! Here you go: {"tool_call": {"name": "get_weather", "arguments": {"location": "Austin"}}}',
    ],
)
def test_parser_recovers_tool_call_across_formats(text):
    pr = parse_tool_call(text)
    assert pr.is_tool_call
    assert pr.tool_call is not None
    assert pr.tool_call.name == "get_weather"
    assert pr.tool_call.arguments.get("location") == "Austin"


def test_parser_returns_no_tool_for_plain_text():
    pr = parse_tool_call("I don't know the weather there, sorry!")
    assert pr.kind == "no_tool"
    assert not pr.is_tool_call


def test_parser_empty_is_no_tool():
    pr = parse_tool_call("")
    assert pr.kind == "no_tool"


def test_parser_malformed_tagged_returns_error():
    pr = parse_tool_call("<tool_call>{this is not json}</tool_call>")
    assert pr.is_error


def test_parser_balanced_brace_walker_handles_nested_strings():
    # A quoted '}' inside a string should not close the outer object.
    text = '{"name": "x", "arguments": {"msg": "hello } world"}}'
    pr = parse_tool_call(text)
    assert pr.is_tool_call
    assert pr.tool_call.arguments["msg"] == "hello } world"


def test_parser_ignores_random_json_that_isnt_a_tool_call():
    pr = parse_tool_call('Here is some metadata: {"version": 2}')
    # Random dict is not a tool call → no_tool.
    assert pr.kind == "no_tool"
