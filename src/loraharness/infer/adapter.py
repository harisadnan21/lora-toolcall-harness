"""Load a base model + optional LoRA adapter for inference.

We keep the heavy ML imports inside the function bodies so that just importing
this module on a CPU-only install (e.g. for running the eval harness against
cached outputs) doesn't pull torch / transformers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    do_sample: bool = False


def load_model(
    base_model: str,
    adapter_path: str | None = None,
    device: str | None = None,
    dtype: str = "bfloat16",
) -> tuple[Any, Any]:
    """Load (model, tokenizer). ``adapter_path=None`` loads the base model only."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype]

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch_dtype,
        device_map=device if device != "mps" else None,
    )
    if device == "mps":
        model = model.to("mps")

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def render_prompt(tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    """Apply the tokenizer's chat template with tool definitions."""
    # Newer transformers accept `tools=` on apply_chat_template. Older ones
    # don't — we fall back to a minimal hand-rolled system prompt in that case.
    try:
        return tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True
        )
    except TypeError:
        sys = {
            "role": "system",
            "content": (
                "You have access to the following tools (JSON): "
                f"{tools}\n"
                'Emit a tool call as: {"tool_call": {"name": "...", "arguments": {...}}}. '
                "If no tool applies, answer in natural language."
            ),
        }
        return tokenizer.apply_chat_template(
            [sys, *messages], tokenize=False, add_generation_prompt=True
        )


def generate(
    model: Any, tokenizer: Any, prompt: str, cfg: GenerationConfig | None = None
) -> str:
    """Single-example generation. Batch generation lives in the harness."""
    import torch

    cfg = cfg or GenerationConfig()
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            do_sample=cfg.do_sample,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = out[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)
