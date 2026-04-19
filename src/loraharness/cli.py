"""CLI entry point: `loraharness <command>`."""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table

from loraharness.data.synth import CaseWeights, generate_dataset, save_jsonl, split
from loraharness.eval.harness import run_suite
from loraharness.eval.report import diff_from_files, render_single

app = typer.Typer(help="LoRA fine-tune + eval harness", no_args_is_help=True)
data_app = typer.Typer(help="Dataset commands")
eval_app = typer.Typer(help="Eval commands")
train_app = typer.Typer(help="Training commands")
app.add_typer(data_app, name="data")
app.add_typer(eval_app, name="eval")
app.add_typer(train_app, name="train")

con = Console()


# --------------------------------------------------------------------------- #
#  data synth / split
# --------------------------------------------------------------------------- #


@data_app.command("synth")
def data_synth(
    out: Path = typer.Option(..., "--out", help="Output .jsonl path"),
    n: int = typer.Option(500, "--n"),
    seed: int = typer.Option(42, "--seed"),
    val_frac: float = typer.Option(0.1, "--val-frac"),
    val_out: Path | None = typer.Option(None, "--val-out"),
) -> None:
    """Generate a synthetic tool-use SFT dataset."""
    examples = generate_dataset(n=n, seed=seed, weights=CaseWeights())
    if val_frac > 0:
        train, val = split(examples, val_frac=val_frac, seed=seed)
        save_jsonl(train, out)
        val_path = val_out or out.with_name(out.stem + "_val.jsonl")
        save_jsonl(val, val_path)
        con.print(f"Wrote [green]{len(train)}[/] train → {out}")
        con.print(f"Wrote [green]{len(val)}[/] val   → {val_path}")
    else:
        save_jsonl(examples, out)
        con.print(f"Wrote [green]{len(examples)}[/] examples → {out}")


# --------------------------------------------------------------------------- #
#  eval run / diff
# --------------------------------------------------------------------------- #


@eval_app.command("run")
def eval_run(
    model: str = typer.Option(..., "--model", help="Model label (for the report)"),
    suite: str = typer.Option("basic_toolcall", "--suite"),
    out: Path = typer.Option(..., "--out"),
    data: Path | None = typer.Option(None, "--data", help="JSONL of examples to eval on"),
    dummy: bool = typer.Option(
        True, "--dummy/--no-dummy", help="Use a stub generate_fn; useful for smoke-testing the harness"
    ),
    adapter: str | None = typer.Option(None, "--adapter"),
) -> None:
    """Run the eval harness and save a JSON result."""
    # Source examples: either a jsonl or generated from a suite YAML.
    if data is not None:
        from loraharness.data.synth import load_jsonl

        examples = load_jsonl(data)
    else:
        suite_path = Path(__file__).parent / "eval" / "suites" / f"{suite}.yaml"
        cfg = yaml.safe_load(suite_path.read_text())
        weights_cfg = cfg.get("weights", {})
        examples = generate_dataset(
            n=cfg.get("n_examples", 20),
            seed=cfg.get("seed", 7),
            weights=CaseWeights(
                call=weights_cfg.get("call", 0.6),
                refuse=weights_cfg.get("refuse", 0.1),
                chat=weights_cfg.get("chat", 0.15),
                clarify=weights_cfg.get("clarify", 0.15),
            ),
        )

    # Generate function.
    if dummy:
        def generate_fn(_prompt: str) -> str:
            # Returns an empty string → parse → no_tool → harness works end-to-end.
            return ""
    else:
        from loraharness.infer.adapter import GenerationConfig, generate, load_model, render_prompt

        mdl, tok = load_model(model, adapter_path=adapter)
        gcfg = GenerationConfig()

        def generate_fn(prompt: str) -> str:
            return generate(mdl, tok, prompt, cfg=gcfg)

        # Replace default render with the tokenizer-aware one.

        def render(ex):  # type: ignore[no-untyped-def]
            msgs = [m.model_dump(mode="json") for m in ex.messages]
            tools = [t.to_openai_schema() for t in ex.tools]
            return render_prompt(tok, msgs, tools)

        result = run_suite(examples, generate_fn, model_label=model, suite_name=suite, render=render)
        result.save(out)
        con.print(_metrics_table(result.metrics))
        con.print(f"Saved result → [green]{out}[/]")
        return

    result = run_suite(examples, generate_fn, model_label=model, suite_name=suite)
    result.save(out)
    con.print(_metrics_table(result.metrics))
    con.print(f"Saved result → [green]{out}[/]")


@eval_app.command("diff")
def eval_diff(
    before: Path = typer.Argument(...),
    after: Path = typer.Argument(...),
    out: Path = typer.Option(Path("reports/diff.md"), "--out"),
) -> None:
    """Render a base-vs-LoRA markdown diff."""
    md = diff_from_files(before, after, out)
    con.print(md)
    con.print(f"Saved diff → [green]{out}[/]")


@eval_app.command("report")
def eval_report(
    result: Path = typer.Argument(...),
    out: Path = typer.Option(Path("reports/report.md"), "--out"),
) -> None:
    """Render a markdown report for a single eval result."""
    data = json.loads(result.read_text())
    md = render_single(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    con.print(md)
    con.print(f"Saved → [green]{out}[/]")


# --------------------------------------------------------------------------- #
#  train
# --------------------------------------------------------------------------- #


@train_app.command("sft")
def train_sft(
    config: Path = typer.Option(..., "--config"),
) -> None:
    """Train a LoRA adapter (requires ``pip install -e '.[train]'``)."""
    from loraharness.train.sft import load_config
    from loraharness.train.sft import train as run_train

    cfg = load_config(config)
    t0 = time.time()
    out_dir = run_train(cfg)
    con.print(f"Training done in {time.time() - t0:.1f}s → [green]{out_dir}[/]")


# --------------------------------------------------------------------------- #
#  helpers
# --------------------------------------------------------------------------- #


def _metrics_table(m: dict) -> Table:
    t = Table(title="Verifier pass rates")
    t.add_column("Verifier")
    t.add_column("N", justify="right")
    t.add_column("Pass rate", justify="right")
    t.add_column("Mean score", justify="right")
    for name, v in sorted(m["per_verifier"].items()):
        t.add_row(
            name,
            str(v["applicable_n"]),
            f"{v['pass_rate'] * 100:.1f}%",
            f"{v['mean_score']:.2f}",
        )
    t.add_section()
    t.add_row("[bold]overall[/]", "", f"[bold]{m['overall_pass_rate'] * 100:.1f}%[/]", "")
    return t


if __name__ == "__main__":
    app()
