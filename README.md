# LoRA Fine-tune + Eval Harness

A focused, reproducible pipeline for teaching a tiny open-weights LLM to emit
structured tool calls, and a programmatic eval harness that measures how well
it does it.

> Built as a deliberately small, legible artifact: the point is the engineering
> loop (synthetic data → LoRA SFT → verifier-based eval → diff report), not the
> model size.

## Why this exists

Most "fine-tuning" demos train a 7B on Alpaca, report a vibes-based win, and
ship. This repo does the opposite:

- **Tiny base model** (Qwen2.5-0.5B / SmolLM2-360M): every training run
  finishes in ~10 minutes on a free Colab T4, so the iteration loop is short
  enough to actually use.
- **Synthetic tool-use dataset**: we generate our own so the distribution is
  controlled and the eval isn't leaking from the training set.
- **Verifier-based eval**: no LLM-as-judge. We programmatically check tool
  choice, argument F1, JSON validity, and refusal behavior. The harness is
  deterministic and cheap to run in CI.
- **Diff report**: every eval produces a `base vs LoRA` markdown table so
  regressions are impossible to miss.

## Repo layout

```
.
├── configs/                    YAML experiment configs
├── src/loraharness/
│   ├── data/                   schemas + synthetic dataset generator
│   ├── train/                  LoRA SFT entry point
│   ├── infer/                  adapter loading + tool-call parsing
│   └── eval/                   verifiers + harness + report
├── notebooks/
│   └── 02_train_lora_colab.ipynb   run the pipeline on Colab
├── tests/                      pytest suite (parser, verifiers, data gen)
└── .github/workflows/ci.yml    lint + smoke test
```

## Quickstart

### Local (CPU-friendly, dry run)

```bash
pip install -e ".[dev]"
loraharness data synth --out data/train.jsonl --n 500
loraharness eval run --model Qwen/Qwen2.5-0.5B-Instruct --suite basic_toolcall --out reports/base.json
```

### Colab (actual training)

Open `notebooks/02_train_lora_colab.ipynb` in Colab. It clones this repo,
installs deps, generates data, trains a LoRA adapter, and runs the eval
harness against both base and adapter, producing a diff report.

## The eval harness

The harness loads a suite (YAML of test cases) and scores each model output
through a chain of verifiers:

| Verifier | What it checks |
|---|---|
| `json_valid` | Output parses as a valid JSON tool call |
| `tool_choice` | Correct tool name selected |
| `required_args_present` | All required args appear |
| `arg_values_match` | Arg values match expected (exact or regex) |
| `no_hallucinated_tools` | Model didn't invent a tool outside the catalog |
| `refusal_correct` | On refusal-required cases, model refuses |

Each verifier returns a `VerifierResult(passed, score, detail)`. The harness
aggregates into per-metric pass rates and an overall composite score.

## Metrics reported

- **Tool choice accuracy** (exact match on tool name)
- **Argument-level F1** (token-level F1 on arg values)
- **JSON validity rate** (did the model even produce parseable output)
- **Hallucination rate** (how often it invented tools)
- **Multi-turn pass rate** (full-dialog consistency)
- **Latency** (median + p95 per example, CPU or GPU)

## Design principles

1. **Deterministic before fancy.** No LLM judge. No flaky eval.
2. **Config over code.** Experiments are YAML diffs.
3. **Parser is the bug.** 80% of tool-use eval bugs live in string parsing;
   the parser is isolated and fuzz-tested.
4. **Small loop, then scale.** The whole thing runs end-to-end on CPU with a
   dummy model before touching a GPU.

## Roadmap

- [ ] v0: synthetic data + SFT + verifier harness + diff report (this repo)
- [ ] v1: multi-turn tool-use dialogs, partial-credit arg scoring
- [ ] v2: DPO / GRPO preference optimization on harness-failed examples
- [ ] v3: serving benchmark (vLLM + adapter hot-swap), latency/cost diff

## License

MIT.
