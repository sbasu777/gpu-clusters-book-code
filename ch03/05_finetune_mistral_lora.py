#!/usr/bin/env python3
"""Chapter 3, section 3.6: LoRA fine-tune of Mistral 7B v0.3 on one H100.

The configuration is the one the chapter settles on:
  LoRA rank 16, alpha 32, dropout 0.05, target modules = all linear projections
  Base in BF16, gradient checkpointing on
  Micro-batch 4, gradient accumulation 4 (effective batch 16)
  Sequence length 2,048
  LR 2e-4, cosine schedule, 5 percent warmup
  8-bit Adam via bitsandbytes
  3 epochs over databricks-dolly-15k / closed_qa

Expect roughly 30 minutes for 3 epochs on one H100 SXM, a peak around 18 GB
with gradient checkpointing, and a loss that drops sharply early then declines
slowly to 30 to 50 percent below the starting value. Flat from the start:
LR too low or wrong target modules. Spikes or NaN: LR too high or clipping off.

Saves the adapter (a few hundred MB). Run 06_merge_adapter.py for the merged
14 GB model that vLLM and TensorRT-LLM load.
"""
import argparse
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
                          Trainer, TrainingArguments)

from dolly_filter import DATASET, format_example

ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
QV_ONLY = ["q_proj", "v_proj"]   # the cheaper fallback when memory is tight


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mistralai/Mistral-7B-v0.3")
    p.add_argument("--model-revision", default=None, help="HF commit SHA; record it in the run log")
    p.add_argument("--dataset-revision", default=None)
    p.add_argument("--output", default="outputs/mistral-7b-lora")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--targets", choices=["all-linear", "qv"], default="all-linear")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--no-grad-checkpointing", action="store_true")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.model_revision,
        torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.config.use_cache = False
    if not args.no_grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                      target_modules=ALL_LINEAR if args.targets == "all-linear" else QV_ONLY,
                      bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = load_dataset(DATASET, split="train", revision=args.dataset_revision)
    ds = ds.filter(lambda r: r["category"] == "closed_qa")

    def tokenize(batch):
        rows = [{k: batch[k][i] for k in batch} for i in range(len(batch["instruction"]))]
        texts = [format_example(r) + tok.eos_token for r in rows]
        return tok(texts, truncation=True, max_length=args.seq_len)

    ds = ds.map(tokenize, batched=True, remove_columns=ds.column_names)
    print(f"{len(ds)} training examples, ~{sum(len(x) for x in ds['input_ids'])/1e3:.0f}k tokens")

    targs = TrainingArguments(
        output_dir=args.output,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        optim="adamw_bnb_8bit",
        bf16=True,
        max_grad_norm=1.0,
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",
        gradient_checkpointing=not args.no_grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=2,   # needs --ipc=host
        seed=0,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds,
                      data_collator=DataCollatorForLanguageModeling(tok, mlm=False))

    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated()/1e9:.1f} GB")

    model.save_pretrained(args.output)
    tok.save_pretrained(args.output)
    print(f"adapter saved to {args.output}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
