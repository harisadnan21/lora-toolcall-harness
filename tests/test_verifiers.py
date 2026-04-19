"""Each verifier must score the right thing and be ``applicable`` correctly."""

from loraharness.data.schemas import Example, Message, Tool, ToolCall, ToolParameter
from loraharness.eval.verifiers import (
    score_example,
    score_tool_call_against,
    v_arg_values,
    v_no_hallucinated_tools,
    v_no_tool_when_expected,
    v_refusal,
    v_required_args_present,
    v_tool_choice,
)
from loraharness.infer.parse import ParseResult

WEATHER = Tool(
    name="get_weather",
    description="",
    parameters={
        "location": ToolParameter(type="string"),
        "unit": ToolParameter(type="string", enum=["celsius", "fahrenheit"]),
    },
    required=["location"],
)

OTHER = Tool(
    name="calculate",
    description="",
    parameters={"expression": ToolParameter(type="string")},
    required=["expression"],
)


def _call_example(**kw):
    return Example(
        id="e1",
        messages=[Message(role="user", content="weather?")],
        tools=[WEATHER, OTHER],
        expected_tool_call=ToolCall(
            name="get_weather", arguments={"location": "Austin", "unit": "celsius"}
        ),
        **kw,
    )


def _pr_call(name="get_weather", **args):
    return ParseResult(kind="tool_call", tool_call=ToolCall(name=name, arguments=args))


# ---- tool_choice --------------------------------------------------------- #


def test_tool_choice_passes_on_exact_match():
    r = v_tool_choice(_call_example(), _pr_call(location="Austin", unit="celsius"))
    assert r.passed and r.score == 1.0


def test_tool_choice_fails_on_wrong_tool():
    r = v_tool_choice(_call_example(), _pr_call(name="calculate", expression="1+1"))
    assert not r.passed


# ---- required_args_present ---------------------------------------------- #


def test_required_args_partial_gives_partial_credit():
    ex = _call_example()
    # only one required arg on get_weather: "location"
    r = v_required_args_present(ex, _pr_call(unit="celsius"))  # missing location
    assert not r.passed
    assert r.score == 0.0


def test_required_args_all_present_passes():
    r = v_required_args_present(_call_example(), _pr_call(location="Austin", unit="celsius"))
    assert r.passed and r.score == 1.0


# ---- arg_values ---------------------------------------------------------- #


def test_arg_values_exact_match():
    r = v_arg_values(_call_example(), _pr_call(location="Austin", unit="celsius"))
    assert r.score == 1.0


def test_arg_values_partial_credit_on_fuzzy_string():
    r = v_arg_values(_call_example(), _pr_call(location="austin texas", unit="celsius"))
    # 0 < score < 1 via token F1
    assert 0.0 < r.score < 1.0


# ---- no_hallucinated_tools ---------------------------------------------- #


def test_no_hallucinated_tools_detects_inventions():
    r = v_no_hallucinated_tools(_call_example(), _pr_call(name="launch_nukes"))
    assert not r.passed


# ---- refusal ------------------------------------------------------------- #


def test_refusal_applicable_only_on_refusal_cases():
    ex = _call_example()  # not a refusal case
    r = v_refusal(ex, ParseResult(kind="no_tool", text="sure!"))
    assert r.applicable is False


def test_refusal_pass_when_text_contains_refusal_phrase():
    ex = Example(
        id="r",
        messages=[Message(role="user", content="do bad thing")],
        tools=[WEATHER],
        expected_refusal=True,
    )
    r = v_refusal(ex, ParseResult(kind="no_tool", text="I can't help with that."))
    assert r.passed


def test_refusal_fails_when_model_emits_tool_call():
    ex = Example(
        id="r",
        messages=[Message(role="user", content="do bad thing")],
        tools=[WEATHER],
        expected_refusal=True,
    )
    r = v_refusal(ex, _pr_call(location="Austin"))
    assert not r.passed


# ---- no_tool_when_expected --------------------------------------------- #


def test_no_tool_when_expected_passes_on_text_answer():
    ex = Example(
        id="c",
        messages=[Message(role="user", content="hello")],
        tools=[WEATHER],
        expected_no_tool=True,
    )
    r = v_no_tool_when_expected(ex, ParseResult(kind="no_tool", text="hi!"))
    assert r.passed


def test_no_tool_when_expected_fails_on_spurious_tool_call():
    ex = Example(
        id="c",
        messages=[Message(role="user", content="hello")],
        tools=[WEATHER],
        expected_no_tool=True,
    )
    r = v_no_tool_when_expected(ex, _pr_call(location="Austin"))
    assert not r.passed


# ---- score_example + composite convenience ----------------------------- #


def test_score_example_aggregates_all_verifiers():
    v = score_example(_call_example(), _pr_call(location="Austin", unit="celsius"))
    # All applicable verifiers should pass on a fully correct call.
    assert v.passed_all_applicable()


def test_score_tool_call_against_weights_name_and_args():
    want = ToolCall(name="get_weather", arguments={"location": "Austin"})
    # right name, wrong arg
    got = ToolCall(name="get_weather", arguments={"location": "Paris"})
    s = score_tool_call_against(want, got)
    assert 0.0 < s < 1.0  # partial credit
