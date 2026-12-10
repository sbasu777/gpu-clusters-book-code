#!/usr/bin/env python3
"""Chapter 4, section 4.6.2: FSDP2 (`fully_shard`) on one 8-GPU node.

Shard each transformer block, then the top-level module, so FSDP can overlap
the next block's AllGather with the current block's compute. Full sharding is
the default; reshard_after_forward=False on a module trades memory back for
speed when you have headroom. Prefetch is on by default.

Launch:  torchrun --standalone --nproc_per_node=8 train_fsdp2.py
For a model that fits on one GPU (the LoRA 7B anchor) DDP is the right choice;
this script exists so you can see FSDP's per-block communication pattern on
the same workload, and as the template for full-parameter fine-tunes that do
not fit on one GPU. Pass --full-finetune to drop LoRA and train every
parameter. Needs PyTorch 2.6 or newer.
"""
import argparse

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from _common import StepTimer, init_distributed, load_model_and_tokenizer, packed_dataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mistralai/Mistral-7B-v0.3")
    p.add_argument("--gpu", default="h100")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--full-finetune", action="store_true")
    args = p.parse_args()

    rank, world, local_rank = init_distributed()
    if args.full_finetune:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        layers = model.model.layers
    else:
        model, tok = load_model_and_tokenizer(args.model, local_rank, args.rank, device_map=False)
        layers = model.base_model.model.model.layers
    model.to("cuda")   # fully_shard moves parameters into DTensor shards from here
    n_params = sum(x.numel() for x in model.parameters())

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    for block in layers:
        fully_shard(block, mp_policy=mp)
    fully_shard(model, mp_policy=mp)

    opt = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad], lr=args.lr)
    data = packed_dataset(tok, args.seq_len)
    sampler = DistributedSampler(TensorDataset(data), num_replicas=world, rank=rank, shuffle=True, seed=0)
    loader = DataLoader(TensorDataset(data), batch_size=args.micro_batch, sampler=sampler,
                        num_workers=2, pin_memory=True, drop_last=True)

    timer = StepTimer(n_params, args.micro_batch * args.seq_len, args.gpu, rank)
    model.train()
    step = 0
    while step < args.steps:
        sampler.set_epoch(step)
        for (batch,) in loader:
            batch = batch.cuda(local_rank, non_blocking=True)
            loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            timer.tick(loss.item())
            step += 1
            if step >= args.steps:
                break
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
