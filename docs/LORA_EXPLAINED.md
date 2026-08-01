# What is LoRA, and what is this project actually doing?

## Part 1: what a language model is, in one paragraph

A language model is a pile of numbers. Hundreds of millions to hundreds of
billions of them. Each number is a dial (a "weight") in a giant network.
When you give the model an input, it runs the input through those dials and
produces an output. Training a model is the process of turning every single
one of those dials to the right value so that inputs produce useful outputs.
Qwen2.5-0.5B has roughly 500 million dials.

## Part 2: what fine-tuning means

A pre-trained model already has all its dials set to reasonable values — it
can answer questions, write code, summarize. But it's a generalist. If you
want it specifically good at, say, emitting structured tool calls for your
five custom APIs, you need to nudge some of those dials. That nudging is
called **fine-tuning**.

There are two ways to fine-tune.

**Full fine-tuning** means you re-train all 500 million dials. This is
expensive, risky, and destructive. You need a lot of GPU memory to hold
gradients for every weight, you can easily "forget" what the model already
knew, and at the end you have a whole new 500M-parameter model file to
store.

**LoRA** (Low-Rank Adaptation) is the clever alternative.

## Part 3: LoRA in one idea

Instead of re-training all the dials, you **leave them all frozen** and you
**add a small side-network next to them**. This side-network is tiny: maybe
1% the size of the original. When the model runs, the input flows through
both the frozen original AND the small side-network, and the outputs are
added together. During training, only the side-network learns.

Picture it like this. Imagine the original model is a huge soundboard with
thousands of knobs. Instead of touching any of those knobs, you clip a small
second soundboard on top of it with a handful of extra knobs that can boost
or cut the signal of the knobs beneath them. You only adjust the extra
knobs. When you're done, you have:

- the original soundboard, untouched (the base model)
- a small second soundboard (the "LoRA adapter") — a few megabytes

At inference time you use both together.

### Why "low-rank"

The side-network is mathematically structured so that each added matrix is
the product of two much smaller matrices: `A` (say, 4096 x 16) and
`B` (16 x 4096). The `16` is called the **rank**. A tiny number.

Multiplied together, `A @ B` gives you a full 4096 x 4096 "patch" matrix
that lines up with the original weight matrix. But you never store the full
patch; you only store `A` and `B`. That's why it's cheap:

- original matrix: 4096 x 4096 = ~16 million weights
- LoRA patch (A and B with rank 16): 4096 x 16 + 16 x 4096 = ~130k weights
- That's roughly **1% the size**.

In our config we use `rank=16`, and we apply these patches to the attention
layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and the MLP layers
(`gate_proj`, `up_proj`, `down_proj`). Those are the 7 places in a
transformer where most of the work happens.

### What LoRA does NOT do

- It does not magically make the model smarter in general.
- It does not add new concepts the base model never saw.
- It can't fix a broken tokenizer or chat template.

What it *does* do is efficiently steer an already-capable model toward a
narrow target behavior with a small amount of data and compute. That's
exactly our situation: Qwen2.5-0.5B-Instruct already understands language
and roughly understands what a tool is; we're steering it to emit tool
calls in our exact canonical format.

## Part 4: so what is this project doing?

Here's the whole project in plain English:

1. **Pick a base model.** Qwen2.5-0.5B-Instruct. It's small (500M dials),
   open-weights, and already chat-tuned. It's mediocre at tool-calling
   out of the box — that's the "before" picture we want to improve.

2. **Generate practice problems.** We write a Python script (`synth.py`)
   that produces 1000 synthetic training examples. Each example looks
   roughly like:

   > **User:** "What's the weather in Austin in celsius?"
   > **Assistant (expected):** `{"tool_call": {"name": "get_weather",
   > "arguments": {"location": "Austin, TX", "unit": "celsius"}}}`

   We deliberately include four kinds of examples: tool calls, refusals,
   small-talk, and underspecified requests. This prevents the model from
   learning the lazy lesson "always emit a tool call."

3. **Train a LoRA adapter.** We show the base model those 1000 examples
   and let it adjust the tiny side-network (the adapter) until it reliably
   produces the expected assistant output. This takes about 10 minutes on
   a free Colab T4. The base model's 500M dials never change. We end up
   with a few-megabyte adapter file.

4. **Build an auto-grader** (this is the hard, impressive part). We built
   an "eval harness" that takes a model, feeds it 20 held-out questions
   it's never seen, and scores each response on seven separate axes:

   - Did it output valid structured JSON?
   - Did it pick the correct tool name?
   - Did it include all required arguments?
   - Are the argument values correct (with partial credit for strings)?
   - Did it invent a tool that doesn't exist?
   - Did it correctly refuse unsafe requests?
   - Did it correctly *not* emit a tool when it shouldn't?

   Crucially, this grader is fully deterministic — no LLM-as-judge. It
   uses simple rules, string matching, and F1 scores. That means it's
   cheap, reproducible, and runnable in CI.

5. **Compare.** We run the grader twice: once on the base model ("before")
   and once on the base + adapter ("after"). The difference is the
   evidence that the fine-tune worked. That diff — a markdown table
   showing `base: 10%` → `LoRA: 78%` on tool choice, for example — is
   the artifact this whole repo is built to produce.

## Part 5: why this is worth putting on your resume

Read the JD again and match each bullet to something we built:

| JD says | We built |
|---|---|
| LLM training (post-training) | LoRA SFT with TRL + PEFT |
| Agentic systems, tool schemas | OpenAI-style tool schemas, multi-tool catalog |
| Rubric or verifier-based learning loops | 7 composable verifiers with applicability gating |
| Evaluation harnesses | Decoupled harness driven by `generate_fn` callable |
| Synthetic data generation | Deterministic 4-case-type generator |
| Iterative improvement from signals | Base-vs-LoRA diff reports highlighting regressions |
| Robust tooling around eval and training | Config-driven CLI, CI, unit tests, typed Pydantic schemas |

The single most valuable thing in the repo is **the harness**, not the
fine-tune. Training a small model is a solved problem — anyone can follow
a tutorial. Building a deterministic, extensible, reproducible evaluation
system around tool-use is the part most candidates skip, and therefore the
part that makes this repo stand out.

## Part 6: the common questions you'll get

**"Why LoRA and not full fine-tuning?"**
Compute. LoRA makes this trainable on a free Colab T4. Full fine-tune of
even a 0.5B model needs ~16GB of GPU memory for activations and optimizer
state. Also: LoRA adapters are cheap to store, cheap to hot-swap at
inference, and don't clobber what the base model already knows.

**"Why rank 16?"**
Empirically a reasonable default for small models. Lower ranks (4-8)
under-fit. Higher ranks (32-64) cost more memory with diminishing returns
at this model size. In v1 of the repo we should ablate this on our own
data — that's a great follow-up experiment.

**"Why do you target MLP layers too? Most people only do attention."**
Tool-use requires copying argument *values* from the prompt to the call,
and that copy operation happens largely in the MLP, not just attention.
Attention-only LoRA tends to help the model decide *which* tool but
underperform on argument accuracy.

**"Why verifiers instead of an LLM judge?"**
Three reasons: cost (we can run the eval in CI for free), determinism
(the same output always produces the same score, so diffs are
trustworthy), and diagnosability (we know *exactly which* axis the model
failed on, not just a vibes-based "it got worse"). An LLM judge is fine
for subjective text quality, but tool-call correctness is literally a
structural property we can check directly.

**"Why is 15% the baseline pass rate in your dummy smoke test?"**
Dummy model returns empty string. Empty string parses as "no tool call."
Out of 20 eval examples, 3 are `chat`/`clarify` cases where "no tool
call" is correct. 3/20 = 15%. That's the floor. Anything a real model
does above 15% is the improvement over "just give up."
