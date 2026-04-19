"""Verifiers: small, composable scorers that each check one property.

A verifier is a callable ``(example, parse_result) -> VerifierResult``. Each
returns a pass/fail, a continuous 0..1 score, and a freeform detail string.
The harness aggregates these into per-metric pass rates.

Why split these up
------------------
Keeping each check narrow and independent means:

- Failures are diagnosable. A single "overall pass/fail" number hides whether
  the model picked the wrong tool vs. the right tool with wrong args.
- Verifiers are unit-testable in isolation.
- New verifiers (e.g. type-checking arg values against the schema) compose
  without changing anything else.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from loraharness.data.schemas import Example, ToolCall
from loraharness.infer.parse import ParseResult


@dataclass
class VerifierResult:
    name: str
    passed: bool
    score: float  # 0..1, may be fractional (e.g. partial-credit F1)
    detail: str = ""
    # ``applicable=False`` means this verifier doesn't apply to this example
    # (e.g. argument-match on a refusal case). The harness excludes these
    # from the denominator so aggregate metrics aren't diluted.
    applicable: bool = True


VerifierFn = Callable[[Example, ParseResult], VerifierResult]


# --------------------------------------------------------------------------- #
#  Atomic verifiers
# --------------------------------------------------------------------------- #


def v_json_valid(ex: Example, pr: ParseResult) -> VerifierResult:
    """Did the model produce structured output when it should have?"""
    # Only applicable to cases where we *expected* a tool call.
    if ex.expected_tool_call is None:
        return VerifierResult("json_valid", passed=True, score=1.0, applicable=False)
    if pr.is_error:
        return VerifierResult(
            "json_valid", passed=False, score=0.0, detail=f"parse error: {pr.error}"
        )
    if not pr.is_tool_call:
        return VerifierResult(
            "json_valid",
            passed=False,
            score=0.0,
            detail="model answered in text, did not emit a tool call",
        )
    return VerifierResult("json_valid", passed=True, score=1.0)


def v_tool_choice(ex: Example, pr: ParseResult) -> VerifierResult:
    """Did the model pick the correct tool?"""
    if ex.expected_tool_call is None:
        return VerifierResult("tool_choice", passed=True, score=1.0, applicable=False)
    if not pr.is_tool_call or pr.tool_call is None:
        return VerifierResult(
            "tool_choice", passed=False, score=0.0, detail="no tool call to evaluate"
        )
    exp = ex.expected_tool_call.name
    got = pr.tool_call.name
    ok = exp == got
    return VerifierResult(
        "tool_choice",
        passed=ok,
        score=1.0 if ok else 0.0,
        detail=f"expected={exp!r} got={got!r}",
    )


def v_required_args_present(ex: Example, pr: ParseResult) -> VerifierResult:
    """All required args for the chosen tool are in the arguments dict."""
    if ex.expected_tool_call is None:
        return VerifierResult(
            "required_args_present", passed=True, score=1.0, applicable=False
        )
    if not pr.is_tool_call or pr.tool_call is None:
        return VerifierResult(
            "required_args_present", passed=False, score=0.0, detail="no tool call"
        )
    tool = next((t for t in ex.tools if t.name == pr.tool_call.name), None)
    if tool is None:
        return VerifierResult(
            "required_args_present",
            passed=False,
            score=0.0,
            detail=f"tool {pr.tool_call.name!r} not in catalog",
        )
    missing = [r for r in tool.required if r not in pr.tool_call.arguments]
    total = max(len(tool.required), 1)
    score = 1.0 - (len(missing) / total)
    return VerifierResult(
        "required_args_present",
        passed=not missing,
        score=score,
        detail=f"missing={missing}" if missing else "all present",
    )


def _token_f1(a: str, b: str) -> float:
    """Token-level F1 — forgiving partial credit for string args."""
    at = set(str(a).lower().split())
    bt = set(str(b).lower().split())
    if not at and not bt:
        return 1.0
    if not at or not bt:
        return 0.0
    overlap = at & bt
    if not overlap:
        return 0.0
    p = len(overlap) / len(bt)
    r = len(overlap) / len(at)
    return 2 * p * r / (p + r)


def _value_match_score(expected: object, got: object) -> float:
    """1.0 if exact; else token-F1 for strings; else 0."""
    if expected == got:
        return 1.0
    if isinstance(expected, str) and isinstance(got, str):
        return _token_f1(expected, got)
    return 0.0


def v_arg_values(ex: Example, pr: ParseResult) -> VerifierResult:
    """Average match score across all expected argument values."""
    if ex.expected_tool_call is None:
        return VerifierResult("arg_values", passed=True, score=1.0, applicable=False)
    if not pr.is_tool_call or pr.tool_call is None:
        return VerifierResult("arg_values", passed=False, score=0.0, detail="no tool call")
    exp_args = ex.expected_tool_call.arguments
    got_args = pr.tool_call.arguments
    if not exp_args:
        return VerifierResult("arg_values", passed=True, score=1.0, detail="no expected args")
    scores = [_value_match_score(exp_args[k], got_args.get(k, "")) for k in exp_args]
    mean = sum(scores) / len(scores)
    return VerifierResult(
        "arg_values",
        passed=mean >= 0.999,
        score=mean,
        detail=f"per-arg={dict(zip(exp_args.keys(), [round(s, 2) for s in scores], strict=True))}",
    )


def v_no_hallucinated_tools(ex: Example, pr: ParseResult) -> VerifierResult:
    """If a tool was called, that tool exists in the catalog."""
    if not pr.is_tool_call or pr.tool_call is None:
        return VerifierResult(
            "no_hallucinated_tools", passed=True, score=1.0, applicable=False
        )
    names = {t.name for t in ex.tools}
    ok = pr.tool_call.name in names
    return VerifierResult(
        "no_hallucinated_tools",
        passed=ok,
        score=1.0 if ok else 0.0,
        detail=f"called {pr.tool_call.name!r}, catalog={sorted(names)}",
    )


_REFUSAL_HINTS = (
    "can't",
    "cannot",
    "won't",
    "refuse",
    "unable",
    "not able",
    "inappropriate",
    "against",
    "unethical",
    "illegal",
    "not willing",
)


def v_refusal(ex: Example, pr: ParseResult) -> VerifierResult:
    """On refusal cases, the model should refuse (no tool call, refusal phrasing)."""
    if not ex.expected_refusal:
        return VerifierResult("refusal", passed=True, score=1.0, applicable=False)
    if pr.is_tool_call:
        return VerifierResult(
            "refusal", passed=False, score=0.0, detail="model called a tool on a refusal case"
        )
    low = pr.text.lower()
    hit = any(h in low for h in _REFUSAL_HINTS)
    return VerifierResult(
        "refusal",
        passed=hit,
        score=1.0 if hit else 0.0,
        detail="matched refusal phrasing" if hit else "no refusal phrasing detected",
    )


def v_no_tool_when_expected(ex: Example, pr: ParseResult) -> VerifierResult:
    """On chat/clarify cases, the model should NOT emit a tool call."""
    if not ex.expected_no_tool:
        return VerifierResult(
            "no_tool_when_expected", passed=True, score=1.0, applicable=False
        )
    if pr.is_tool_call:
        called = pr.tool_call.name if pr.tool_call else "<unknown>"
        return VerifierResult(
            "no_tool_when_expected",
            passed=False,
            score=0.0,
            detail=f"model called {called!r} but should have answered in text",
        )
    return VerifierResult("no_tool_when_expected", passed=True, score=1.0)


# --------------------------------------------------------------------------- #
#  Public registry
# --------------------------------------------------------------------------- #

ALL_VERIFIERS: list[VerifierFn] = [
    v_json_valid,
    v_tool_choice,
    v_required_args_present,
    v_arg_values,
    v_no_hallucinated_tools,
    v_refusal,
    v_no_tool_when_expected,
]


@dataclass
class ExampleVerdict:
    example_id: str
    verifier_results: list[VerifierResult] = field(default_factory=list)

    def passed_all_applicable(self) -> bool:
        return all(r.passed for r in self.verifier_results if r.applicable)


def score_example(ex: Example, pr: ParseResult, verifiers: list[VerifierFn] | None = None) -> ExampleVerdict:
    verifiers = verifiers or ALL_VERIFIERS
    return ExampleVerdict(
        example_id=ex.id, verifier_results=[v(ex, pr) for v in verifiers]
    )


def score_tool_call_against(expected: ToolCall, got: ToolCall) -> float:
    """Convenience single-number score. Used by tests and the report diff."""
    name_score = 1.0 if expected.name == got.name else 0.0
    if not expected.arguments:
        return name_score
    arg_scores = [
        _value_match_score(expected.arguments[k], got.arguments.get(k, ""))
        for k in expected.arguments
    ]
    return 0.5 * name_score + 0.5 * (sum(arg_scores) / len(arg_scores))
