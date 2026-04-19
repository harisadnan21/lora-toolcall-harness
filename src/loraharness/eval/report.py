"""Render eval results to Markdown, with optional base-vs-LoRA diff."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _fmt_delta(before: float, after: float) -> str:
    d = (after - before) * 100
    sign = "+" if d >= 0 else ""
    arrow = "↑" if d > 0.5 else ("↓" if d < -0.5 else "·")
    return f"{sign}{d:.1f}pp {arrow}"


def render_single(result: dict[str, Any]) -> str:
    m = result["metrics"]
    lines = [
        f"# Eval report — {result['suite_name']}",
        "",
        f"- Model: **{result['model_label']}**",
        f"- Examples: **{result['n_examples']}**",
        f"- Overall pass rate: **{_fmt_pct(m['overall_pass_rate'])}**",
        "",
        "## Per-verifier",
        "",
        "| Verifier | N | Pass rate | Mean score |",
        "|---|---:|---:|---:|",
    ]
    for name, v in sorted(m["per_verifier"].items()):
        lines.append(
            f"| `{name}` | {v['applicable_n']} | {_fmt_pct(v['pass_rate'])} | {v['mean_score']:.2f} |"
        )
    if m.get("latency"):
        lines += [
            "",
            "## Latency",
            "",
            f"- median: **{m['latency']['median_ms']:.0f} ms**",
            f"- p95: **{m['latency']['p95_ms']:.0f} ms**",
            f"- mean: **{m['latency']['mean_ms']:.0f} ms**",
        ]
    return "\n".join(lines) + "\n"


def render_diff(before: dict[str, Any], after: dict[str, Any]) -> str:
    bm, am = before["metrics"], after["metrics"]
    lines = [
        f"# Eval diff — {before['suite_name']}",
        "",
        f"- Before: **{before['model_label']}**",
        f"- After:  **{after['model_label']}**",
        f"- Examples: **{before['n_examples']}** vs **{after['n_examples']}**",
        "",
        "## Overall",
        "",
        "| | Before | After | Δ |",
        "|---|---:|---:|---:|",
        f"| overall pass rate | {_fmt_pct(bm['overall_pass_rate'])} | {_fmt_pct(am['overall_pass_rate'])} | {_fmt_delta(bm['overall_pass_rate'], am['overall_pass_rate'])} |",
        "",
        "## Per-verifier pass rate",
        "",
        "| Verifier | Before | After | Δ |",
        "|---|---:|---:|---:|",
    ]
    all_names = sorted(set(bm["per_verifier"]) | set(am["per_verifier"]))
    for n in all_names:
        b = bm["per_verifier"].get(n, {"pass_rate": 0.0})
        a = am["per_verifier"].get(n, {"pass_rate": 0.0})
        lines.append(
            f"| `{n}` | {_fmt_pct(b['pass_rate'])} | {_fmt_pct(a['pass_rate'])} | {_fmt_delta(b['pass_rate'], a['pass_rate'])} |"
        )

    # Regressions (examples that passed before and fail after) — narrative value.
    br = {r["example_id"] for r in before["records"] if _rec_passed(r)}
    ar = {r["example_id"] for r in after["records"] if _rec_passed(r)}
    new_wins = sorted(ar - br)
    regressions = sorted(br - ar)
    lines += [
        "",
        "## Movement",
        "",
        f"- New wins (failed before, pass after): **{len(new_wins)}**",
        f"- Regressions (passed before, fail after): **{len(regressions)}**",
    ]
    if regressions[:5]:
        lines.append("")
        lines.append("### Top regressions")
        for rid in regressions[:5]:
            lines.append(f"- `{rid}`")
    return "\n".join(lines) + "\n"


def _rec_passed(rec: dict[str, Any]) -> bool:
    return all(r["passed"] for r in rec["verdict"]["results"] if r["applicable"])


def diff_from_files(before_path: str | Path, after_path: str | Path, out_path: str | Path) -> str:
    before = json.loads(Path(before_path).read_text())
    after = json.loads(Path(after_path).read_text())
    md = render_diff(before, after)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(md)
    return md
