"""Schema-level invariants."""

import pytest
from pydantic import ValidationError

from loraharness.data.schemas import Example, Message, Tool, ToolCall, ToolParameter


def test_tool_required_must_be_in_parameters():
    with pytest.raises(ValidationError):
        Tool(
            name="foo",
            description="",
            parameters={"a": ToolParameter(type="string")},
            required=["a", "b"],  # "b" not declared
        )


def test_tool_name_must_be_identifier_like():
    with pytest.raises(ValidationError):
        Tool(name="no spaces", description="")


def test_example_expected_call_must_reference_known_tool():
    tool = Tool(
        name="get_weather",
        description="",
        parameters={"location": ToolParameter(type="string")},
        required=["location"],
    )
    # valid
    Example(
        id="1",
        messages=[Message(role="user", content="weather?")],
        tools=[tool],
        expected_tool_call=ToolCall(name="get_weather", arguments={"location": "Austin"}),
    )
    # invalid: tool name not in catalog
    with pytest.raises(ValidationError):
        Example(
            id="2",
            messages=[Message(role="user", content="x")],
            tools=[tool],
            expected_tool_call=ToolCall(name="unknown_tool", arguments={}),
        )


def test_tool_to_openai_schema_shape():
    t = Tool(
        name="ping",
        description="do a ping",
        parameters={"host": ToolParameter(type="string")},
        required=["host"],
    )
    s = t.to_openai_schema()
    assert s["type"] == "function"
    assert s["function"]["name"] == "ping"
    assert s["function"]["parameters"]["required"] == ["host"]
    assert "host" in s["function"]["parameters"]["properties"]


def test_toolcall_canonical_json_is_order_stable():
    a = ToolCall(name="x", arguments={"b": 2, "a": 1})
    b = ToolCall(name="x", arguments={"a": 1, "b": 2})
    assert a.canonical_json() == b.canonical_json()
