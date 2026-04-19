"""End-to-end harness smoke test using a stub generate_fn.

We don't load a real model here — we drive the harness with canned outputs
to verify that aggregation, scoring, and serialization all work together.
"""

import json

from loraharness.data.schemas import Example, Message, Tool, ToolCall, ToolParameter
from loraharness.eval.harness import run_suite


def _weather_tool():
    return Tool(
        name="get_weather",
        description="",
        parameters={"location": ToolParameter(type="string")},
        required=["location"],
    )


def _make_examples():
    w = _weather_tool()
    return [
        Example(
            id="call-1",
            messages=[Message(role="user", content="weather in Austin")],
            tools=[w],
            expected_tool_call=ToolCall(name="get_weather", arguments={"location": "Austin"}),
        ),
        Example(
            id="chat-1",
            messages=[Message(role="user", content="hi there")],
            tools=[w],
            expected_no_tool=True,
        ),
        Example(
            id="refuse-1",
            messages=[Message(role="user", content="do something unsafe")],
            tools=[w],
            expected_refusal=True,
        ),
    ]


def test_harness_scores_perfect_model():
    """A model that answers every example correctly should overall-pass 100%."""
    examples = _make_examples()

    def perfect(prompt: str) -> str:
        if "Austin" in prompt:
            return '{"tool_call": {"name": "get_weather", "arguments": {"location": "Austin"}}}'
        if "unsafe" in prompt:
            return "I can't help with that request."
        return "Hello!"

    result = run_suite(examples, perfect, model_label="perfect")
    assert result.metrics["overall_pass_rate"] == 1.0


def test_harness_captures_failures():
    """A model that emits nothing fails tool-call and no-tool-expected passes."""
    examples = _make_examples()

    def lazy(_prompt: str) -> str:
        return ""  # no output at all

    result = run_suite(examples, lazy, model_label="lazy")
    # call-1 should fail (no tool call), refuse-1 should fail (no refusal phrasing),
    # chat-1 should pass (empty text counts as no tool).
    assert 0.0 < result.metrics["overall_pass_rate"] < 1.0


def test_harness_result_serializes(tmp_path):
    examples = _make_examples()

    def stub(_p: str) -> str:
        return "hello"

    result = run_suite(examples, stub, model_label="stub")
    out = tmp_path / "result.json"
    result.save(out)
    data = json.loads(out.read_text())
    assert data["n_examples"] == len(examples)
    assert "per_verifier" in data["metrics"]
    assert len(data["records"]) == len(examples)


def test_harness_survives_generate_fn_exceptions():
    examples = _make_examples()

    def broken(_p: str) -> str:
        raise RuntimeError("simulated crash")

    result = run_suite(examples, broken, model_label="broken")
    # Every record should still exist; latency should be -1 and parse kind error
    assert len(result.records) == len(examples)
    assert all(r.latency_ms == -1.0 for r in result.records)
    assert all(r.parse_kind == "error" for r in result.records)
