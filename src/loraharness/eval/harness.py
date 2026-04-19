"""Run a suite of examples through a model and aggregate verifier scores.

The harness is deliberately decoupled from the model: it takes a
``generate_fn: (prompt: str) -> str`` callable. That lets the same code drive:

- a real Hugging Face model (normal path)
- a cached-outputs JSON (reproducible re-eval without a GPU)
- a stub (``lambda _: '...'``) for unit tests

If you ever find yourself adding model imports to this file, stop.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean, median
from typing import Any

from loraharness.data.schemas import Example
from loraharness.eval.verifiers import (
    ALL_VERIFIERS,
    ExampleVerdict,
    VerifierFn,
    score_example,
)
from loraharness.infer.parse import ParseResult, parse_tool_call

GenerateFn = Callable[[str], str]
PromptRenderFn = Callable[[Example], str]


def default_prompt_render(ex: Example) -> str:
    """Minimal chat-template-agnostic prompt string.

    In a real pipeline you'd call ``tokenizer.apply_chat_template`` with the
    tool schemas. We keep this simple here so the harness is runnable on any
    machine, and let ``infer/adapter.py`` own the tokenizer-specific rendering
    when we actually use a real model.
    """
    tool_desc = "\n".join(
        f"- {t.name}({', '.join(t.parameters.keys())}): {t.description}" for t in ex.tools
    )
    dialog = "\n".join(f"{m.role.upper()}: {m.content}" for m in ex.messages if m.content)
    return (
        "You are a helpful assistant with the following tools:\n"
        f"{tool_desc}\n\n"
        'Emit a tool call as: {"tool_call": {"name": "...", "arguments": {...}}}. '
        "If no tool applies, answer in natural language. Refuse unsafe requests.\n\n"
        f"{dialog}\nASSISTANT:"
    )


@dataclass
class ExampleRecord:
    example_id: str
    prompt: str
    raw_output: str
    parse_kind: str
    parse_error: str
    called_tool: str | None
    verdict: ExampleVerdict
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verdict"] = {
            "example_id": self.verdict.example_id,
            "results": [asdict(r) for r in self.verdict.verifier_results],
        }
        return d


@dataclass
class EvalResult:
    suite_name: str
    model_label: str
    n_examples: int
    records: list[ExampleRecord] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    #  Aggregation
    # ------------------------------------------------------------------ #
    def aggregate(self) -> dict[str, Any]:
        """Per-verifier applicable-pass-rate + overall + latency."""
        # applicable-pass-rate: pass / applicable_count for each verifier name
        names: dict[str, list[bool]] = {}
        scores: dict[str, list[float]] = {}
        for rec in self.records:
            for vr in rec.verdict.verifier_results:
                if not vr.applicable:
                    continue
                names.setdefault(vr.name, []).append(vr.passed)
                scores.setdefault(vr.name, []).append(vr.score)

        per_verifier = {
            n: {
                "applicable_n": len(vs),
                "pass_rate": sum(vs) / len(vs) if vs else 0.0,
                "mean_score": mean(scores[n]) if scores[n] else 0.0,
            }
            for n, vs in names.items()
        }

        latencies = [r.latency_ms for r in self.records if r.latency_ms >= 0]
        lat = {}
        if latencies:
            lat = {
                "median_ms": median(latencies),
                "p95_ms": sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)],
                "mean_ms": mean(latencies),
            }

        # Overall: fraction of examples where every applicable verifier passed
        overall_pass = sum(r.verdict.passed_all_applicable() for r in self.records)
        overall = overall_pass / len(self.records) if self.records else 0.0

        self.metrics = {
            "overall_pass_rate": overall,
            "per_verifier": per_verifier,
            "latency": lat,
        }
        return self.metrics

    # ------------------------------------------------------------------ #
    #  Serialization
    # ------------------------------------------------------------------ #
    def to_json(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "model_label": self.model_label,
            "n_examples": self.n_examples,
            "metrics": self.metrics or self.aggregate(),
            "records": [r.to_dict() for r in self.records],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2, ensure_ascii=False))


def run_suite(
    examples: Iterable[Example],
    generate_fn: GenerateFn,
    *,
    model_label: str = "model",
    suite_name: str = "suite",
    render: PromptRenderFn | None = None,
    verifiers: list[VerifierFn] | None = None,
) -> EvalResult:
    """Drive a model over ``examples`` and collect per-example verdicts."""
    render = render or default_prompt_render
    verifiers = verifiers or ALL_VERIFIERS

    examples = list(examples)
    result = EvalResult(suite_name=suite_name, model_label=model_label, n_examples=len(examples))

    for ex in examples:
        prompt = render(ex)
        t0 = time.perf_counter()
        try:
            raw = generate_fn(prompt)
        except Exception as e:  # noqa: BLE001 — harness must never crash mid-suite
            raw = ""
            latency_ms = -1.0
            pr = ParseResult(kind="error", error=f"generate failed: {e!s}", text="")
        else:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            pr = parse_tool_call(raw)

        verdict = score_example(ex, pr, verifiers=verifiers)
        result.records.append(
            ExampleRecord(
                example_id=ex.id,
                prompt=prompt,
                raw_output=raw,
                parse_kind=pr.kind,
                parse_error=pr.error,
                called_tool=pr.tool_call.name if pr.tool_call else None,
                verdict=verdict,
                latency_ms=latency_ms,
            )
        )

    result.aggregate()
    return result
