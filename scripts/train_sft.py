#!/usr/bin/env python3
"""Joint SFT training for the two MAS roles on A100.

Trains ONE model on both the orchestrator role examples and the subagent role
examples produced by `mas_labeling sft`.  Each example is a chat `messages`
list (system, user, assistant, ...); loss is computed only on assistant turns
(the exact JSON action / question targets), never on prompts or tool results.

Supported modes:
  qlora  (default) 4-bit NF4 LoRA; fits one A100 80GB for a 70B model.
  lora             bf16 LoRA; 2 x A100 80GB with DeepSpeed ZeRO-3 (or 1 GPU
                   for smaller models).
  full             full fine-tune; use 2+ A100 with ZeRO-3 via accelerate.

Examples:
  # 1 x A100 80GB, joint QLoRA on all role examples:
  python scripts/train_sft.py \
      --data-dir runs/browsecomp-strict-10000/sft \
      --model Qwen/Qwen2.5-72B-Instruct \
      --method qlora \
      --output-dir runs/sft/joint-qlora

  # 2 x A100 80GB, LoRA with ZeRO-3 (launch with accelerate):
  accelerate launch --config_file scripts/accelerate_2xa100_zero3.yaml \
      scripts/train_sft.py --data-dir runs/browsecomp-strict-10000/sft \
      --method lora --output-dir runs/sft/joint-lora

The script depends on torch/transformers/peft/datasets and is intentionally
not imported by the labeling or evaluation code paths.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Joint orchestrator+subagent SFT on A100")
    parser.add_argument(
        "--data-dir",
        action="append",
        default=None,
        help="SFT output directory (contains sft_role_examples-*.jsonl) or a single JSONL file; repeatable",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--output-dir", default="runs/sft/joint")
    parser.add_argument("--method", choices=["qlora", "lora", "full"], default="qlora")
    parser.add_argument("--roles", default="orchestrator,subagent", help="comma-separated roles to train on")
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=None, help="default: 2e-4 LoRA/QLoRA, 1e-5 full")
    parser.add_argument("--batch-size", type=int, default=1, help="per-device micro batch size")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-strategy", choices=["epoch", "steps", "no"], default="epoch")
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--attn-implementation",
        default=os.environ.get("ATTN_IMPL", "flash_attention_2"),
        help="flash_attention_2 (default on A100), sdpa, or eager",
    )
    parser.add_argument("--deepspeed", default=None, help="optional DeepSpeed JSON config path")
    parser.add_argument("--merge-adapter", action="store_true", help="merge LoRA weights and save a full HF model")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--max-examples", type=int, default=None, help="debug: cap the number of training examples")
    parser.add_argument("--dry-run", action="store_true", help="validate data + tokenization only, no model load")
    return parser.parse_args(argv)


def resolve_jsonl_files(inputs: list[str]) -> list[str]:
    files: list[str] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            files.extend(sorted(glob.glob(str(path / "sft_role_examples-*.jsonl"))))
        elif path.is_file():
            files.append(str(path))
        else:
            raise FileNotFoundError(f"SFT input path not found: {item}")
    files = sorted(dict.fromkeys(files))
    if not files:
        raise FileNotFoundError(
            "no sft_role_examples-*.jsonl files found; run `mas_labeling sft --run-dir ...` first"
        )
    return files


def load_rows(files: list[str], roles: set[str], max_examples: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for file in files:
        with open(file, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("role") not in roles:
                    continue
                rows.append(row)
                if max_examples is not None and len(rows) >= max_examples:
                    return rows
    return rows


def build_prefix_stable_labels(tokenizer: Any, messages: list[dict[str, str]]) -> tuple[list[int], list[int]]:
    """Tokenize a chat and label only assistant-turn tokens.

    Uses the tokenizer's chat template.  For each assistant message the
    prefix (with a generation prompt) and the prefix including that assistant
    turn are rendered and must be token-prefix-consistent with the full
    rendering; otherwise a clear error is raised so an incompatible chat
    template never silently corrupts the training targets.
    """
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(full_ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        if index == 0:
            raise ValueError("assistant message cannot be first in a training example")
        prefix_text = tokenizer.apply_chat_template(
            messages[:index], tokenize=False, add_generation_prompt=True
        )
        upto_text = tokenizer.apply_chat_template(
            messages[: index + 1], tokenize=False, add_generation_prompt=False
        )
        prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        upto_ids = tokenizer(upto_text, add_special_tokens=False)["input_ids"]
        if (
            len(prefix_ids) >= len(upto_ids)
            or upto_ids[: len(prefix_ids)] != prefix_ids
            or full_ids[: len(upto_ids)] != upto_ids
        ):
            raise ValueError(
                "chat template is not prefix-stable; cannot compute assistant-only labels safely"
            )
        for position in range(len(prefix_ids), len(upto_ids)):
            labels[position] = full_ids[position]
    if all(label == -100 for label in labels):
        raise ValueError("example has no assistant target tokens")
    return full_ids, labels


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        import torch
        from datasets import Dataset
        from transformers import AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:  # pragma: no cover - GPU-only dependency
        print(f"missing training dependency: {exc}", file=sys.stderr)
        return 2

    files = resolve_jsonl_files(args.data_dir or ["runs/browsecomp-strict-10000/sft"])
    roles = {role.strip() for role in args.roles.split(",") if role.strip()}
    rows = load_rows(files, roles, args.max_examples)
    if not rows:
        raise SystemExit(f"no training rows found for roles {sorted(roles)} in {files}")
    role_counts: dict[str, int] = {}
    for row in rows:
        role_counts[row["role"]] = role_counts.get(row["role"], 0) + 1
    print(f"Loaded {len(rows)} examples from {len(files)} shard(s): {role_counts}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    encoded: list[dict[str, Any]] = []
    dropped_too_long = 0
    for row in rows:
        ids, labels = build_prefix_stable_labels(tokenizer, row["messages"])
        if len(ids) > args.max_seq_len:
            dropped_too_long += 1
            continue
        encoded.append({"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)})
    if not encoded:
        raise SystemExit("all examples were dropped; raise --max-seq-len")
    print(f"Tokenized {len(encoded)} examples (dropped {dropped_too_long} longer than {args.max_seq_len} tokens)")

    if args.dry_run:
        summary = {
            "dry_run": True,
            "model": args.model,
            "method": args.method,
            "files": files,
            "examples_used": len(encoded),
            "dropped_too_long": dropped_too_long,
            "role_counts": role_counts,
            "target_tokens": int(sum(sum(1 for x in ex["labels"] if x != -100) for ex in encoded)),
            "total_tokens": int(sum(len(ex["input_ids"]) for ex in encoded)),
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    # ------------------------------------------------------------ model setup
    load_kwargs: dict[str, Any] = {
        "revision": args.revision,
        "trust_remote_code": args.trust_remote_code,
        "torch_dtype": torch.bfloat16,
        "attn_implementation": args.attn_implementation,
    }
    if args.attn_implementation == "flash_attention_2" and not torch.cuda.is_available():
        print("CUDA not available: falling back to attn_implementation='sdpa'", file=sys.stderr)
        load_kwargs["attn_implementation"] = "sdpa"

    tuning_mode = args.method
    if tuning_mode == "qlora":
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = {"": int(os.environ.get("LOCAL_RANK", "0"))}
        model = _load_model(args, load_kwargs)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model = get_peft_model(model, _lora_config(args, LoraConfig))
        lr_default = 2e-4
        optim = "paged_adamw_8bit"
    elif tuning_mode == "lora":
        from peft import LoraConfig, get_peft_model

        model = _load_model(args, load_kwargs)
        model = get_peft_model(model, _lora_config(args, LoraConfig))
        lr_default = 2e-4
        optim = "adamw_torch_fused"
    else:
        model = _load_model(args, load_kwargs)
        lr_default = 1e-5
        optim = "adamw_torch_fused"

    if args.method != "full" and args.deepspeed:
        model.config.use_cache = False
    if hasattr(model, "config"):
        model.config.use_cache = False
    if args.method in {"lora", "full"}:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100.0 * trainable / max(1, total):.3f}%)")

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, labels, attention = [], [], []
        for item in batch:
            pad = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [tokenizer.pad_token_id] * pad)
            labels.append(item["labels"] + [-100] * pad)
            attention.append(item["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }

    dataset = Dataset.from_list(encoded)
    training_kwargs: dict[str, Any] = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate if args.learning_rate is not None else lr_default,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=True,
        tf32=True,
        gradient_checkpointing=args.method in {"full", "lora"},
        optim=optim,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        ddp_find_unused_parameters=False if args.method != "full" else None,
    )
    if args.deepspeed:
        training_kwargs["deepspeed"] = args.deepspeed
    training_args = TrainingArguments(**training_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collate,
        tokenizer=tokenizer,
    )
    trainer.train()

    final_dir = Path(args.output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    if args.method in {"qlora", "lora"}:
        if args.merge_adapter:
            merged = model.merge_and_unload()
            merged.save_pretrained(str(final_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(final_dir))
        else:
            model.save_pretrained(str(final_dir))
            tokenizer.save_pretrained(str(final_dir))
    else:
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

    summary = {
        "model": args.model,
        "method": args.method,
        "output_dir": args.output_dir,
        "final_dir": str(final_dir),
        "merged": bool(args.merge_adapter),
        "examples_used": len(encoded),
        "dropped_too_long": dropped_too_long,
        "role_counts": role_counts,
        "trainable_parameters": int(trainable),
        "total_parameters": int(total),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": training_args.learning_rate,
        "max_seq_len": args.max_seq_len,
        "seed": args.seed,
        "deepspeed": args.deepspeed,
        "attn_implementation": load_kwargs["attn_implementation"],
        "files": files,
    }
    summary_path = Path(args.output_dir) / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved SFT model to {final_dir}; summary: {summary_path}")
    return 0


def _lora_config(args: argparse.Namespace, lora_cls: Any) -> Any:
    return lora_cls(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )


def _load_model(args: argparse.Namespace, kwargs: dict[str, Any]) -> Any:
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(args.model, **kwargs)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
