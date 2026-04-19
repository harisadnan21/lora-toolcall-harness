"""LoRA SFT training entry point.

Design notes
------------
We apply the chat template ourselves rather than relying on TRL's auto-handling.
Two reasons:

1. Tool-schema handling differs across transformer versions, and explicit
   rendering means the exact strings we train on are inspectable (`sample.txt`
   is written alongside the model so you can grep it).
2. It keeps this script model-agnostic: swap Qwen2.5 for SmolLM2 or Llama-3.2
   and nothing else needs to change.

LoRA target choice: we hit both attention (q/k/v/o) AND MLP (gate/up/down).
Attention-only adapters underperform on tool use because the "which argument
value to copy" decision happens in the MLP.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from loraharness.data.load import examples_to_sft_records
from loraharness.data.synth import load_jsonl


@dataclass
class SFTConfig:
    base_model: str
    train_path: str
    val_path: str | None
    max_seq_len: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    lora_targets: list[str]
    output_dir: str
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    num_train_epochs: float
    learning_rate: float
    warmup_ratio: float
    lr_scheduler_type: str
    logging_steps: int
    save_steps: int
    eval_steps: int
    bf16: bool
    load_in_4bit: bool
    optim: str
    gradient_checkpointing: bool
    report_to: str


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path, config_dir: str | Path | None = None) -> SFTConfig:
    path = Path(path)
    config_dir = Path(config_dir) if config_dir else path.parent
    raw = yaml.safe_load(path.read_text())
    if "_base" in raw:
        base_path = config_dir / raw.pop("_base")
        base = yaml.safe_load(base_path.read_text())
        raw = _merge(base, raw)
    return SFTConfig(
        base_model=raw["model"]["base"],
        train_path=raw["data"]["train_path"],
        val_path=raw["data"].get("val_path"),
        max_seq_len=raw["data"]["max_seq_len"],
        lora_r=raw["lora"]["r"],
        lora_alpha=raw["lora"]["alpha"],
        lora_dropout=raw["lora"]["dropout"],
        lora_targets=raw["lora"]["target_modules"],
        output_dir=raw["train"]["output_dir"],
        per_device_train_batch_size=raw["train"]["per_device_train_batch_size"],
        gradient_accumulation_steps=raw["train"]["gradient_accumulation_steps"],
        num_train_epochs=raw["train"]["num_train_epochs"],
        learning_rate=raw["train"]["learning_rate"],
        warmup_ratio=raw["train"]["warmup_ratio"],
        lr_scheduler_type=raw["train"]["lr_scheduler_type"],
        logging_steps=raw["train"]["logging_steps"],
        save_steps=raw["train"]["save_steps"],
        eval_steps=raw["train"]["eval_steps"],
        bf16=raw["train"]["bf16"],
        load_in_4bit=raw["model"].get("load_in_4bit", False),
        optim=raw["train"]["optim"],
        gradient_checkpointing=raw["train"]["gradient_checkpointing"],
        report_to=raw["train"]["report_to"],
    )


def _render_records(records: list[dict[str, Any]], tokenizer) -> list[dict[str, str]]:
    """Apply chat template to each SFT record and return ``[{"text": ...}, ...]``."""
    out = []
    for rec in records:
        try:
            text = tokenizer.apply_chat_template(
                rec["messages"],
                tools=rec.get("tools") or None,
                tokenize=False,
                add_generation_prompt=False,
            )
        except TypeError:
            # Older transformers: no `tools=` kwarg. Prepend a system note.
            sys = {
                "role": "system",
                "content": "Tools available (JSON): " + json.dumps(rec.get("tools", [])),
            }
            text = tokenizer.apply_chat_template(
                [sys, *rec["messages"]], tokenize=False, add_generation_prompt=False
            )
        out.append({"text": text})
    return out


def train(cfg: SFTConfig) -> str:
    """Train a LoRA adapter. Returns the path it was saved to."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig as TRLSFTConfig
    from trl import SFTTrainer

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    # --- Tokenizer ---------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Model -------------------------------------------------------------
    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16 if cfg.bf16 else torch.float32,
    }
    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **model_kwargs)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    # --- Data --------------------------------------------------------------
    train_examples = load_jsonl(cfg.train_path)
    train_records = _render_records(examples_to_sft_records(train_examples), tokenizer)
    train_ds = Dataset.from_list(train_records)

    eval_ds = None
    if cfg.val_path and Path(cfg.val_path).exists():
        val_examples = load_jsonl(cfg.val_path)
        val_records = _render_records(examples_to_sft_records(val_examples), tokenizer)
        eval_ds = Dataset.from_list(val_records)

    # Write a few formatted samples for inspection.
    sample_path = Path(cfg.output_dir) / "sample.txt"
    sample_path.write_text(
        "\n\n=== SAMPLE ===\n\n".join(r["text"] for r in train_records[:3])
    )

    # --- LoRA + TRL config -------------------------------------------------
    peft_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_targets,
        bias="none",
        task_type="CAUSAL_LM",
    )

    trl_cfg = TRLSFTConfig(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        eval_steps=cfg.eval_steps if eval_ds is not None else None,
        bf16=cfg.bf16,
        optim=cfg.optim,
        gradient_checkpointing=cfg.gradient_checkpointing,
        report_to=cfg.report_to,
        max_seq_length=cfg.max_seq_len,
        dataset_text_field="text",
        save_total_limit=2,
    )

    trainer = SFTTrainer(
        model=model,
        args=trl_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=peft_cfg,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    return cfg.output_dir
